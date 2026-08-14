#!/usr/bin/env python3
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""A16S4 INT4 torch 单算子 e2e: ND pertensor / NZ per-group / ND per-group（含转置用例）

flow: npu_weight_quant_preprocess -> npu_weight_quant_batchmatmul
约定：
- torch 侧 INT4 weight 以 uint8 载体传入：非转置 [K, N/2]（沿 N 打包，低 nibble 为偶数 n）；
  转置（逻辑 [K,N] strides [1,K]）为 uint8 [K/2, N] strides [1, K/2]（沿 K 打包，低 nibble 为偶数 k）
- out_weight_format 传 ACL_FORMAT_ND(=2) 走 ND 直拷路径；不传（None）走 NZ_C0_16 路径
- 转置 weight 时 per-channel antiquant_scale 需 1D [N]；per-group 需转置 scale（view [G,N] strides [1,G]）
"""

import numpy as np
import torch
import torch_npu  # noqa: F401

torch.manual_seed(42)
FP16 = 5  # torch ScalarType Half
INT4 = 285  # torch_npu.int4
ACL_FORMAT_ND = 2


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


def test_nd_pertensor(M, K, N, trans=False):
    tag = "ND pertensor" + ("(trans)" if trans else "")
    print(f"\n=== {tag}: M={M} K={K} N={N} ===")
    w_np, x = gen_data(M, K, N)
    scale = torch.tensor([0.5, 1.0, 1.5, 2.0] * (N // 4), dtype=torch.float16)
    y_golden = (x.float() @ (w_np.float() * scale.float())).numpy()

    weight = make_weight(w_np, trans)
    out_weight, out_scale, _, _ = torch.ops.npu.npu_weight_quant_preprocess(
        weight, scale.npu(), FP16, INT4, FP16, None, None, None, 0, ACL_FORMAT_ND
    )
    print(
        f"  out_weight: {out_weight.shape} {out_weight.dtype} strides={out_weight.stride()} "
        f"format={torch_npu.get_npu_format(out_weight)}"
    )

    # ND 直拷为物理透传，out_weight 与 weight 逻辑值应逐元素一致
    ok_copy = torch.equal(out_weight.cpu(), weight.cpu())
    print(f"  preprocess 直拷透传: {'OK' if ok_copy else 'MISMATCH'}")

    y = torch.ops.npu.npu_weight_quant_batchmatmul(
        x.npu(), out_weight, out_scale, antiquant_group_size=0, weight_dtype=INT4
    )
    ret = check(y_golden, y.cpu().float().numpy(), tag)
    return ret | (0 if ok_copy else 1)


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


def test_nd_pergroup(M, K, N, gs, trans=False):
    tag = f"ND per-group gs={gs}" + ("(trans)" if trans else "")
    print(f"\n=== {tag}: M={M} K={K} N={N} ===")
    G = K // gs
    w_np, x = gen_data(M, K, N)
    scale = torch.tensor(
        [0.5, 1.0, 1.5, 2.0] * (G * N // 4), dtype=torch.float16
    ).reshape(G, N)
    wd = (w_np.float().reshape(G, gs, N) * scale.float().unsqueeze(1)).reshape(K, N)
    y_golden = (x.float() @ wd).numpy()

    weight = make_weight(w_np, trans)
    # 转置 weight 需配转置 scale：view [G, N] strides [1, G]（物理 [N, G]）
    scale_npu = (
        torch.from_numpy(np.ascontiguousarray(scale.numpy().T)).npu().t()
        if trans
        else scale.npu()
    )
    out_weight, out_scale, _, _ = torch.ops.npu.npu_weight_quant_preprocess(
        weight, scale_npu, FP16, INT4, FP16, None, None, None, gs, ACL_FORMAT_ND
    )
    print(
        f"  out_weight: {out_weight.shape} strides={out_weight.stride()} "
        f"format={torch_npu.get_npu_format(out_weight)}, out_scale strides={out_scale.stride()}"
    )

    ok_copy = torch.equal(out_weight.cpu(), weight.cpu())
    print(f"  preprocess 直拷透传: {'OK' if ok_copy else 'MISMATCH'}")

    y = torch.ops.npu.npu_weight_quant_batchmatmul(
        x.npu(), out_weight, out_scale, antiquant_group_size=gs, weight_dtype=INT4
    )
    ret = check(y_golden, y.cpu().float().numpy(), tag)
    return ret | (0 if ok_copy else 1)


if __name__ == "__main__":
    ret = 0
    ret |= test_nd_pertensor(16, 256, 128)
    ret |= test_nd_pertensor(16, 512, 256)
    ret |= test_nd_pertensor(16, 256, 128, trans=True)
    ret |= test_nd_pertensor(16, 512, 256, trans=True)
    ret |= test_nz_pergroup(16, 256, 128, 64)
    ret |= test_nz_pergroup(16, 512, 256, 128)
    ret |= test_nd_pergroup(16, 256, 128, 64)
    ret |= test_nd_pergroup(16, 512, 256, 128)
    ret |= test_nd_pergroup(16, 256, 128, 64, trans=True)
    ret |= test_nd_pergroup(16, 512, 256, 128, trans=True)
    print("\n" + ("ALL TORCH TESTS PASSED" if ret == 0 else "SOME FAILED"))
    raise SystemExit(ret)
