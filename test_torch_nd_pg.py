#!/usr/bin/env python3
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""A16S4 INT4 torch 单算子 e2e: per-tensor / ND per-channel(转置) / NZ per-group / ND per-group(转置)

flow: npu_weight_quant_preprocess -> npu_weight_quant_batchmatmul
约定（无 out_weight_format 参数，ND/NZ 由接口按 weight 属性内部判定）：
- torch 侧 INT4 weight 以 uint8 载体传入：非转置 [K, N/2]（沿 N 打包，低 nibble 为偶数 n）；
  转置（逻辑 [K,N] strides [1,K]）为 uint8 [K/2, N] strides [1, K/2]（沿 K 打包，低 nibble 为偶数 k）
- per-tensor（scale 单元素）：不支持 NZ，转置/非转置一律 ND 直拷
- per-channel / per-group：非转置 → NZ 转换；转置 → ND 直拷
- 转置 weight 时 per-channel antiquant_scale 需 1D [N]；per-group 需转置 scale（view [G,N] strides [1,G]）
"""

import numpy as np
import torch
import torch_npu  # noqa: F401

torch.manual_seed(42)
FP16 = 5  # torch ScalarType Half
INT4 = 285  # torch_npu.int4


def pack_int4(w_np):
    # [K, N] int8 (-8..7) -> uint8 [K, N/2], low nibble = even n
    w = (w_np.numpy() & 0xF).astype("uint8")
    return (w[:, 1::2] << 4) | w[:, 0::2]


def pack_int4_along_k(w_np):
    # [K, N] int8 -> uint8 [N, K/2] 物理（沿 K 打包, low nibble = even k）
    # 注意 numpy ufunc 对转置视图输入会产出 F-order 数组，必须显式转 C 连续
    w = (w_np.numpy() & 0xF).astype("uint8")
    return np.ascontiguousarray((w[1::2, :].T << 4) | w[0::2, :].T)


def make_weight(w_np, trans):
    if trans:
        # uint8 [K/2, N] strides [1, K/2] -> ACL INT4 [K, N] strides [1, K]
        return torch.from_numpy(pack_int4_along_k(w_np)).npu().t()
    return torch.from_numpy(pack_int4(w_np)).npu()


def check(y_golden, y_actual, name):
    diff = abs(y_golden - y_actual)
    rel = diff / (abs(y_golden) + 1e-8)
    bad = ((diff > 1e-2) & (rel > 1e-3)).sum()
    print(
        f"  {name}: max diff={diff.max():.4g}, mismatch={bad}/{y_golden.size}",
        "PASS" if bad == 0 else "FAIL",
    )
    return 0 if bad == 0 else 1


def gen_data(M, K, N):
    # 全部使用 fp16 精确可表示的值，保证与 CPU golden bit-exact
    w_np = torch.randint(-8, 8, (K, N), dtype=torch.int8)
    x = torch.tensor(
        [0.5, -0.5, 1.0, -1.0] * (M * K // 4), dtype=torch.float16
    ).reshape(M, K)
    return w_np, x


def check_nd_passthrough(out_weight, weight, tag):
    """ND 直拷为物理透传，out_weight 与 weight 逻辑值应逐元素一致，且 format 保持 ND"""
    ok_copy = torch.equal(out_weight.cpu(), weight.cpu())
    ok_fmt = torch_npu.get_npu_format(out_weight) == 2  # ACL_FORMAT_ND
    print(
        f"  preprocess 直拷透传: {'OK' if ok_copy else 'MISMATCH'}, format ND: {'OK' if ok_fmt else 'UNEXPECTED'}"
    )
    return 0 if (ok_copy and ok_fmt) else 1


def test_pertensor(M, K, N, trans=False):
    """per-tensor（scale 单元素）：不支持 NZ，转置/非转置均 ND 直拷"""
    tag = "per-tensor ND" + ("(trans)" if trans else "")
    print(f"\n=== {tag}: M={M} K={K} N={N} ===")
    w_np, x = gen_data(M, K, N)
    scale = torch.tensor([1.5], dtype=torch.float16)
    y_golden = (x.float() @ (w_np.float() * scale.float())).numpy()

    weight = make_weight(w_np, trans)
    out_weight, out_scale, _, _ = torch.ops.npu.npu_weight_quant_preprocess(
        weight, scale.npu(), FP16, INT4, FP16, None, None, None, 0
    )
    print(
        f"  out_weight: {out_weight.shape} {out_weight.dtype} strides={out_weight.stride()} "
        f"format={torch_npu.get_npu_format(out_weight)}"
    )

    ret = check_nd_passthrough(out_weight, weight, tag)
    y = torch.ops.npu.npu_weight_quant_batchmatmul(
        x.npu(), out_weight, out_scale, antiquant_group_size=0, weight_dtype=INT4
    )
    return ret | check(y_golden, y.cpu().float().numpy(), tag)


def test_nd_perchannel_trans(M, K, N):
    """per-channel + 转置 weight -> 内部判定走 ND 直拷"""
    tag = "ND per-channel(trans)"
    print(f"\n=== {tag}: M={M} K={K} N={N} ===")
    w_np, x = gen_data(M, K, N)
    scale = torch.tensor([0.5, 1.0, 1.5, 2.0] * (N // 4), dtype=torch.float16)
    y_golden = (x.float() @ (w_np.float() * scale.float())).numpy()

    weight = make_weight(w_np, trans=True)
    out_weight, out_scale, _, _ = torch.ops.npu.npu_weight_quant_preprocess(
        weight, scale.npu(), FP16, INT4, FP16, None, None, None, 0
    )
    print(
        f"  out_weight: {out_weight.shape} {out_weight.dtype} strides={out_weight.stride()} "
        f"format={torch_npu.get_npu_format(out_weight)}"
    )

    ret = check_nd_passthrough(out_weight, weight, tag)
    y = torch.ops.npu.npu_weight_quant_batchmatmul(
        x.npu(), out_weight, out_scale, antiquant_group_size=0, weight_dtype=INT4
    )
    return ret | check(y_golden, y.cpu().float().numpy(), tag)


def test_nz_pergroup(M, K, N, gs):
    tag = f"NZ per-group gs={gs}"
    print(f"\n=== {tag}: M={M} K={K} N={N} ===")
    G = K // gs
    w_np, x = gen_data(M, K, N)
    scale = torch.tensor(
        [0.5, 1.0, 1.5, 2.0] * (G * N // 4), dtype=torch.float16
    ).reshape(G, N)
    wd = (w_np.float().reshape(G, gs, N) * scale.float().unsqueeze(1)).reshape(K, N)
    y_golden = (x.float() @ wd).numpy()

    weight = make_weight(w_np, trans=False)
    out_weight, out_scale, _, _ = torch.ops.npu.npu_weight_quant_preprocess(
        weight, scale.npu(), FP16, INT4, FP16, None, None, None, gs
    )
    print(
        f"  out_weight: {out_weight.shape} format={torch_npu.get_npu_format(out_weight)}"
    )

    y = torch.ops.npu.npu_weight_quant_batchmatmul(
        x.npu(), out_weight, out_scale, antiquant_group_size=gs, weight_dtype=INT4
    )
    return check(y_golden, y.cpu().float().numpy(), tag)


def test_nd_pergroup_trans(M, K, N, gs):
    """per-group + 转置 weight -> 内部判定走 ND 直拷（配转置 scale）"""
    tag = f"ND per-group(trans) gs={gs}"
    print(f"\n=== {tag}: M={M} K={K} N={N} ===")
    G = K // gs
    w_np, x = gen_data(M, K, N)
    scale = torch.tensor(
        [0.5, 1.0, 1.5, 2.0] * (G * N // 4), dtype=torch.float16
    ).reshape(G, N)
    wd = (w_np.float().reshape(G, gs, N) * scale.float().unsqueeze(1)).reshape(K, N)
    y_golden = (x.float() @ wd).numpy()

    weight = make_weight(w_np, trans=True)
    # 转置 weight 需配转置 scale：view [G, N] strides [1, G]（物理 [N, G]）
    scale_npu = torch.from_numpy(np.ascontiguousarray(scale.numpy().T)).npu().t()
    out_weight, out_scale, _, _ = torch.ops.npu.npu_weight_quant_preprocess(
        weight, scale_npu, FP16, INT4, FP16, None, None, None, gs
    )
    print(
        f"  out_weight: {out_weight.shape} strides={out_weight.stride()} "
        f"format={torch_npu.get_npu_format(out_weight)}, out_scale strides={out_scale.stride()}"
    )

    ret = check_nd_passthrough(out_weight, weight, tag)
    y = torch.ops.npu.npu_weight_quant_batchmatmul(
        x.npu(), out_weight, out_scale, antiquant_group_size=gs, weight_dtype=INT4
    )
    return ret | check(y_golden, y.cpu().float().numpy(), tag)


if __name__ == "__main__":
    ret = 0
    # per-tensor（scale 单元素）转置/非转置均 ND
    ret |= test_pertensor(16, 256, 128)
    ret |= test_pertensor(16, 512, 256)
    ret |= test_pertensor(16, 256, 128, trans=True)
    ret |= test_pertensor(16, 512, 256, trans=True)
    # per-channel 转置 -> ND
    ret |= test_nd_perchannel_trans(16, 256, 128)
    ret |= test_nd_perchannel_trans(16, 512, 256)
    # per-group 非转置 -> NZ
    ret |= test_nz_pergroup(16, 256, 128, 64)
    ret |= test_nz_pergroup(16, 512, 256, 128)
    # per-group 转置 -> ND
    ret |= test_nd_pergroup_trans(16, 256, 128, 64)
    ret |= test_nd_pergroup_trans(16, 512, 256, 128)
    print("\n" + ("ALL TORCH TESTS PASSED" if ret == 0 else "SOME FAILED"))
    raise SystemExit(ret)
