#!/usr/bin/env python3
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""A16S4 INT4 torch 单算子变体 + 负向用例（对照 STC F-02~F-15 / T-12/T-14/T-19/T-21/T-22 / V3 入口）

正向：2D scale、bias(FP16)、BF16 x/scale、big-K、小 K/N=16、K/N 非 16 对齐(NZ padding)、
     per-group gs=32/256、V3(inner_precise=1) ND 载体直入、per-tensor（scale 单元素，转置/非转置 ND）、
     转置 weight 自动走 ND（原 T-19 负向语义更新为正向）
负向：per-tensor gs>0 拒绝、per-group gs=0 / K 不整除拒绝、scale 形状不匹配拒绝、NZ 格式输入拒绝
"""

import numpy as np
import torch
import torch_npu  # noqa: F401

torch.manual_seed(42)
FP16 = 5  # torch ScalarType Half
BF16 = 15  # torch ScalarType BFloat16
INT4 = 285  # torch_npu.int4
ACL_FORMAT_ND = 2  # torch_npu.get_npu_format 返回值，用于断言 ND 输出

results = []  # (name, passed)


def pack_int4(w_np):
    # [K, N] int8 (-8..7) -> uint8 [K, N/2], low nibble = even n
    w = (w_np.numpy() & 0xF).astype("uint8")
    return (w[:, 1::2] << 4) | w[:, 0::2]


def pack_int4_along_k(w_np):
    # [K, N] int8 -> uint8 [N, K/2] 物理（沿 K 打包, low nibble = even k）
    w = (w_np.numpy() & 0xF).astype("uint8")
    return np.ascontiguousarray((w[1::2, :].T << 4) | w[0::2, :].T)


def gen(M, K, N):
    # fp16/bf16 精确可表示的数据，保证与 CPU golden bit-exact（bf16 仅输出舍入差）
    w_np = torch.randint(-8, 8, (K, N), dtype=torch.int8)
    x = torch.tensor(
        [0.5, -0.5, 1.0, -1.0] * (M * K // 4), dtype=torch.float16
    ).reshape(M, K)
    return w_np, x


def run_case(name, y_golden, y_actual, atol=1e-2, rtol=1e-3):
    diff = abs(y_golden - y_actual)
    rel = diff / (abs(y_golden) + 1e-8)
    bad = ((diff > atol) & (rel > rtol)).sum()
    ok = bad == 0
    print(
        f"  {name}: max diff={diff.max():.4g}, mismatch={bad}/{y_golden.size}",
        "PASS" if ok else "FAIL",
    )
    results.append((name, ok))


def expect_fail(name, fn, keyword="161002"):
    try:
        fn()
    except RuntimeError as e:
        hit = keyword is None or keyword in str(e)
        print(
            f"  {name}: rejected as expected",
            "PASS" if hit else f"FAIL (keyword '{keyword}' not found)",
        )
        results.append((name, hit))
        return
    except Exception as e:  # 其他异常类型也算拒绝，但打印出来供排查
        print(
            f"  {name}: rejected with {type(e).__name__}: {str(e).splitlines()[0][:120]} PASS"
        )
        results.append((name, True))
        return
    print(f"  {name}: NOT rejected (unexpected success) FAIL")
    results.append((name, False))


def preprocess(weight, scale, x_st, scale_st, gs=0, bias=None):
    return torch.ops.npu.npu_weight_quant_preprocess(
        weight, scale, x_st, INT4, scale_st, None, bias, None, gs
    )


def wqbmm(x, out_w, out_s, gs=0, bias=None, inner_precise=0):
    return torch.ops.npu.npu_weight_quant_batchmatmul(
        x,
        out_w,
        out_s,
        bias=bias,
        antiquant_group_size=gs,
        inner_precise=inner_precise,
        weight_dtype=INT4,
    )


def golden_pc(x, w_np, scale, bias=None):
    y = x.float() @ (w_np.float() * scale.float().reshape(-1))
    if bias is not None:
        y = y + bias.float().reshape(-1)
    return y.numpy()


def golden_pg(x, w_np, scale, gs, bias=None):
    K, N = w_np.shape
    G = K // gs
    wd = (w_np.float().reshape(G, gs, N) * scale.float().unsqueeze(1)).reshape(K, N)
    y = x.float() @ wd
    if bias is not None:
        y = y + bias.float().reshape(-1)
    return y.numpy()


# ---------- 正向用例 ----------


def test_pc_scale_2d(M=16, K=256, N=128):
    """F-02: NZ per-channel, scale [1, N]"""
    w_np, x = gen(M, K, N)
    scale = torch.tensor([0.5, 1.0, 1.5, 2.0] * (N // 4), dtype=torch.float16).reshape(
        1, N
    )
    weight = torch.from_numpy(pack_int4(w_np)).npu()
    ow, os_, _, _ = preprocess(weight, scale.npu(), FP16, FP16)
    y = wqbmm(x.npu(), ow, os_)
    run_case("pc_scale_2d[1,N]", golden_pc(x, w_np, scale), y.cpu().float().numpy())


def test_pc_bias(M=16, K=256, N=128, bias_2d=False):
    """F-04/F-05: NZ per-channel + bias [N] / [1,N]"""
    w_np, x = gen(M, K, N)
    shape = (1, N) if bias_2d else (N,)
    scale = torch.tensor([0.5, 1.0, 1.5, 2.0] * (N // 4), dtype=torch.float16).reshape(
        shape
    )
    bias = torch.tensor([0.5, -1.0, 1.5, -0.5] * (N // 4), dtype=torch.float16).reshape(
        shape
    )
    weight = torch.from_numpy(pack_int4(w_np)).npu()
    ow, os_, _, ob = preprocess(weight, scale.npu(), FP16, FP16, bias=bias.npu())
    y = wqbmm(x.npu(), ow, os_, bias=ob)
    tag = "pc_bias[1,N]" if bias_2d else "pc_bias[N]"
    run_case(tag, golden_pc(x, w_np, scale, bias), y.cpu().float().numpy())


def test_pc_bf16(M=16, K=256, N=128):
    """F-03: NZ per-channel, bf16 x/scale（判定按 bf16 输出舍入放宽）"""
    w_np, x = gen(M, K, N)
    x = x.bfloat16()
    scale = torch.tensor([0.5, 1.0, 1.5, 2.0] * (N // 4), dtype=torch.bfloat16)
    weight = torch.from_numpy(pack_int4(w_np)).npu()
    ow, os_, _, _ = preprocess(weight, scale.npu(), BF16, BF16)
    y = wqbmm(x.npu(), ow, os_)
    run_case(
        "pc_bf16",
        golden_pc(x, w_np, scale),
        y.cpu().float().numpy(),
        atol=0.01,
        rtol=0.01,
    )


def test_pc_shapes(M, K, N, tag):
    """F-06 big-K / F-13/F-14 小 K,N=16 / F-15 K 非 16 对齐（NZ padding）"""
    w_np, x = gen(M, K, N)
    scale = torch.tensor([0.5, 1.0, 1.5, 2.0] * (N // 4), dtype=torch.float16)
    weight = torch.from_numpy(pack_int4(w_np)).npu()
    ow, os_, _, _ = preprocess(weight, scale.npu(), FP16, FP16)
    y = wqbmm(x.npu(), ow, os_)
    run_case(f"pc_{tag}", golden_pc(x, w_np, scale), y.cpu().float().numpy())


def test_pg(M, K, N, gs, tag, bf16=False, bias_flag=False):
    """F-07~F-12: NZ per-group 变体"""
    G = K // gs
    w_np, x = gen(M, K, N)
    if bf16:
        x = x.bfloat16()
    st = torch.bfloat16 if bf16 else torch.float16
    xst = BF16 if bf16 else FP16
    scale = torch.tensor([0.5, 1.0, 1.5, 2.0] * (G * N // 4), dtype=st).reshape(G, N)
    bias = (
        torch.tensor([0.5, -1.0, 1.5, -0.5] * (N // 4), dtype=st) if bias_flag else None
    )
    weight = torch.from_numpy(pack_int4(w_np)).npu()
    ow, os_, _, ob = preprocess(
        weight,
        scale.npu(),
        xst,
        xst,
        gs=gs,
        bias=bias.npu() if bias is not None else None,
    )
    y = wqbmm(x.npu(), ow, os_, gs=gs, bias=ob if bias is not None else None)
    atol, rtol = (0.01, 0.01) if bf16 else (1e-2, 1e-3)
    run_case(
        f"pg_{tag}",
        golden_pg(x, w_np, scale, gs, bias),
        y.cpu().float().numpy(),
        atol,
        rtol,
    )


def test_v3_pc_nd(M=16, K=256, N=128):
    """wqbmmv3 入口（inner_precise=1）+ INT4 ND weight（ND 载体直接喂 wqbmm，无需 preprocess）"""
    w_np, x = gen(M, K, N)
    scale = torch.tensor([0.5, 1.0, 1.5, 2.0] * (N // 4), dtype=torch.float16)
    weight = torch.from_numpy(pack_int4(w_np)).npu()
    y = wqbmm(x.npu(), weight, scale.npu(), inner_precise=1)
    run_case(
        "v3_pc_nd(inner_precise=1)", golden_pc(x, w_np, scale), y.cpu().float().numpy()
    )


def test_pc_trans_nd(M=16, K=256, N=128):
    """per-channel + 转置 weight -> preprocess 内部判定走 ND 直拷"""
    w_np, x = gen(M, K, N)
    scale = torch.tensor([0.5, 1.0, 1.5, 2.0] * (N // 4), dtype=torch.float16)
    weight = (
        torch.from_numpy(pack_int4_along_k(w_np)).npu().t()
    )  # [K/2, N] strides [1, K/2]
    ow, os_, _, _ = preprocess(weight, scale.npu(), FP16, FP16)
    ok_fmt = torch_npu.get_npu_format(ow) == ACL_FORMAT_ND
    ok_copy = torch.equal(ow.cpu(), weight.cpu())
    print(
        f"  pc_trans_nd: out format ND {'OK' if ok_fmt else 'UNEXPECTED'}, "
        f"直拷透传 {'OK' if ok_copy else 'MISMATCH'}"
    )
    results.append(("pc_trans_nd(format/copy)", ok_fmt and ok_copy))
    y = wqbmm(x.npu(), ow, os_)
    run_case("pc_trans_nd", golden_pc(x, w_np, scale), y.cpu().float().numpy())


def test_pertensor(M=16, K=256, N=128, trans=False):
    """per-tensor（scale 单元素）：不支持 NZ，转置/非转置均 ND 直拷"""
    w_np, x = gen(M, K, N)
    scale = torch.tensor([1.5], dtype=torch.float16)
    weight = torch.from_numpy(pack_int4(w_np)).npu()
    if trans:
        weight = torch.from_numpy(pack_int4_along_k(w_np)).npu().t()
    ow, os_, _, _ = preprocess(weight, scale.npu(), FP16, FP16)
    tag = "pertensor(trans)" if trans else "pertensor"
    ok_fmt = torch_npu.get_npu_format(ow) == ACL_FORMAT_ND
    ok_copy = torch.equal(ow.cpu(), weight.cpu())
    print(
        f"  {tag}: out format ND {'OK' if ok_fmt else 'UNEXPECTED'}, "
        f"直拷透传 {'OK' if ok_copy else 'MISMATCH'}"
    )
    results.append((f"{tag}(format/copy)", ok_fmt and ok_copy))
    y = wqbmm(x.npu(), ow, os_)
    run_case(tag, golden_pc(x, w_np, scale), y.cpu().float().numpy())


# ---------- 负向用例 ----------


def make_trans_weight(K=256, N=128):
    w_np = torch.randint(-8, 8, (K, N), dtype=torch.int8)
    return (
        torch.from_numpy(pack_int4_along_k(w_np)).npu().t()
    )  # [K/2, N] strides [1, K/2]


def test_trans_pc_auto_nd():
    """T-19 语义更新：转置 weight + per-channel scale 不再报错，内部判定走 ND 直拷（NZ 不支持转置）"""
    w = make_trans_weight()
    scale = torch.ones(128, dtype=torch.float16).npu()
    ow, os_, _, _ = preprocess(w, scale, FP16, FP16)
    ok = torch_npu.get_npu_format(ow) == 2 and tuple(ow.stride()) == (1, 128)
    print(
        f"  trans_pc_auto_nd(转置自动走ND): format/strides {'PASS' if ok else 'FAIL'}"
    )
    results.append(("trans_pc_auto_nd", ok))


def test_trans_pg_auto_nd():
    """转置 weight + per-group scale 不再报错，内部判定走 ND 直拷"""
    w = make_trans_weight()
    scale = (
        torch.ones(128, 4, dtype=torch.float16).npu().t()
    )  # 物理 [N, G]，view [G, N]=[4, 128] strides [1, 4]
    ow, os_, _, _ = preprocess(w, scale, FP16, FP16, gs=64)
    ok = torch_npu.get_npu_format(ow) == 2 and tuple(ow.stride()) == (1, 128)
    print(
        f"  trans_pg_auto_nd(转置自动走ND): format/strides {'PASS' if ok else 'FAIL'}"
    )
    results.append(("trans_pg_auto_nd", ok))


def test_neg_pertensor_with_gs():
    """per-tensor scale {1} + k_group_size>0（矛盾输入）-> CheckKGroupSizeZero 拒绝"""

    def fn():
        w = torch.from_numpy(
            pack_int4(torch.randint(-8, 8, (256, 128), dtype=torch.int8))
        ).npu()
        preprocess(w, torch.ones(1, dtype=torch.float16).npu(), FP16, FP16, gs=64)

    expect_fail("neg_pertensor_with_gs(per-tensor+gs>0拒绝)", fn)


def test_neg_pg_gs0():
    """T-22: per-group scale 但 k_group_size=0 -> CheckKGroupSizeValid 拒绝"""

    def fn():
        scale = torch.ones(4, 128, dtype=torch.float16).npu()
        w = torch.from_numpy(
            pack_int4(torch.randint(-8, 8, (256, 128), dtype=torch.int8))
        ).npu()
        preprocess(w, scale, FP16, FP16, gs=0)

    expect_fail("neg_pg_gs0(gs=0拒绝)", fn)


def test_neg_pg_gs48():
    """T-21: K=256 不整除 gs=48 -> 拒绝"""

    def fn():
        scale = torch.ones(5, 128, dtype=torch.float16).npu()
        w = torch.from_numpy(
            pack_int4(torch.randint(-8, 8, (256, 128), dtype=torch.int8))
        ).npu()
        preprocess(w, scale, FP16, FP16, gs=48)

    expect_fail("neg_pg_gs48(K不整除gs拒绝)", fn)


def test_neg_pc_scale_mismatch():
    """T-12: per-channel scale 长度与 N 不匹配 -> 拒绝"""

    def fn():
        w = torch.from_numpy(
            pack_int4(torch.randint(-8, 8, (256, 128), dtype=torch.int8))
        ).npu()
        preprocess(w, torch.ones(144, dtype=torch.float16).npu(), FP16, FP16)

    expect_fail("neg_pc_scale_mismatch(N不匹配拒绝)", fn)


def test_neg_pg_scale_g_mismatch():
    """T-14: per-group scale G 与 K/gs 不匹配 -> 拒绝"""

    def fn():
        scale = torch.ones(5, 128, dtype=torch.float16).npu()  # 应为 G=4
        w = torch.from_numpy(
            pack_int4(torch.randint(-8, 8, (256, 128), dtype=torch.int8))
        ).npu()
        preprocess(w, scale, FP16, FP16, gs=64)

    expect_fail("neg_pg_scale_g_mismatch(G不匹配拒绝)", fn)


def test_neg_pc_scale_with_gs():
    """T-09: per-channel 1D scale + k_group_size>0（矛盾输入）-> 拒绝"""

    def fn():
        w = torch.from_numpy(
            pack_int4(torch.randint(-8, 8, (256, 128), dtype=torch.int8))
        ).npu()
        preprocess(w, torch.ones(128, dtype=torch.float16).npu(), FP16, FP16, gs=64)

    expect_fail("neg_pc_scale_with_gs(T-09 1D scale+gs>0拒绝)", fn)


def test_neg_weight_nz_format():
    """T-16: 输入 weight 为 NZ 格式 -> 拒绝（CheckWeightFormatND）"""

    def fn():
        w = torch.from_numpy(
            pack_int4(torch.randint(-8, 8, (256, 128), dtype=torch.int8))
        ).npu()
        w_nz = torch_npu.npu_format_cast(w, 29)  # ACL_FORMAT_FRACTAL_NZ
        preprocess(w_nz, torch.ones(128, dtype=torch.float16).npu(), FP16, FP16)

    expect_fail("neg_weight_nz_format(T-16 NZ weight拒绝)", fn, keyword=None)


def test_neg_scale_nz_format():
    """T-18: 输入 scale 为 NZ 格式 -> 拒绝（CheckWeightScaleFormatND）"""

    def fn():
        w = torch.from_numpy(
            pack_int4(torch.randint(-8, 8, (256, 128), dtype=torch.int8))
        ).npu()
        scale = torch_npu.npu_format_cast(
            torch.ones(1, 128, dtype=torch.float16).npu(), 29
        )
        preprocess(w, scale, FP16, FP16)

    expect_fail("neg_scale_nz_format(T-18 NZ scale拒绝)", fn, keyword=None)


if __name__ == "__main__":
    # 正向
    test_pc_scale_2d()
    test_pc_bias(bias_2d=False)
    test_pc_bias(bias_2d=True)
    test_pc_bf16()
    test_pc_shapes(16, 1024, 512, "bigk")
    test_pc_shapes(16, 16, 16, "small_k16_n16")
    test_pc_shapes(16, 250, 120, "k250_n120_non16align")
    test_pg(16, 256, 128, 32, "gs32")
    test_pg(16, 512, 256, 256, "gs256")
    test_pg(16, 256, 128, 64, "bf16_gs64", bf16=True)
    test_pg(16, 256, 128, 64, "bias_gs64", bias_flag=True)
    test_pg(16, 1024, 512, 64, "bigk_gs64")
    test_v3_pc_nd()
    test_pc_trans_nd()
    test_pertensor()
    test_pertensor(trans=True)
    # 转置自动走 ND（原 T-19 负向语义更新为正向）
    test_trans_pc_auto_nd()
    test_trans_pg_auto_nd()
    # 负向
    test_neg_pertensor_with_gs()
    test_neg_pg_gs0()
    test_neg_pg_gs48()
    test_neg_pc_scale_mismatch()
    test_neg_pg_scale_g_mismatch()
    test_neg_pc_scale_with_gs()
    test_neg_weight_nz_format()
    test_neg_scale_nz_format()

    failed = [n for n, ok in results if not ok]
    print(
        f"\n{len(results) - len(failed)}/{len(results)} passed"
        + (f", FAILED: {failed}" if failed else ", ALL PASSED")
    )
    raise SystemExit(1 if failed else 0)
