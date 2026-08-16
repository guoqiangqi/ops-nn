#!/usr/bin/env python3
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""A16F4 (FP4_E2M1) torch 单算子 e2e: NZ per-group / MX（非转置 weight）
flow: npu_weight_quant_preprocess (uint8 载体 ND -> NZ_C0_8 fake) -> npu_weight_quant_batchmatmul
FP4 不支持 per-channel（SRS）；MX kGroupSize 固定 32
"""

import numpy as np
import torch
import torch_npu  # noqa: F401

torch.manual_seed(42)
FP16 = 5  # torch ScalarType Half
FP4 = 296  # torch_npu.float4_e2m1fn_x2
E8M0 = 293  # torch_npu.float8_e8m0fnu

# FP4_E2M1 nibble -> value
FP4_VALS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)


def pack_fp4(w_np):
    # [K, N] float64 FP4 可表示值 -> uint8 [K, N/2]，low nibble = even n
    sign = (w_np < 0).astype("uint8") << 3
    mag = np.abs(w_np)
    nib = np.array(
        [np.argmin(np.abs(FP4_VALS - v)) for v in mag.ravel()], dtype=np.uint8
    ).reshape(w_np.shape)
    nib = (nib | sign).astype("uint8")
    return (nib[:, 1::2] << 4) | nib[:, 0::2]


def unpack_fp4(packed):
    lo = (packed & 0xF).astype(np.int64)
    hi = (packed >> 4).astype(np.int64)
    out = np.empty((packed.shape[0], packed.shape[1] * 2), dtype=np.int64)
    out[:, 0::2] = lo
    out[:, 1::2] = hi
    return np.where(out >= 8, -FP4_VALS[out - 8], FP4_VALS[out])


def e8m0_decode(b):
    # FLOAT8_E8M0: 纯指数，value = 2^(e-127)
    return np.power(2.0, b.astype(np.int64) - 127)


def compare(tag, y_golden, y_actual):
    diff = abs(y_golden - y_actual)
    rel = diff / (abs(y_golden) + 1e-8)
    bad = ((diff > 1e-2) & (rel > 1e-3)).sum()
    print(f"[{tag}] max abs diff: {diff.max():.4g}, mismatch: {bad} / {y_golden.size}")
    ok = bad == 0
    print(f"[{tag}] {'PASS' if ok else 'FAIL'}")
    return ok


def test_pergroup(M=16, K=256, N=128, gs=64):
    tag = f"NZ per-group gs={gs} K={K} N={N}"
    print(f"\n=== {tag} ===")
    G = K // gs
    # FP4 可表示值，保证 golden 与 kernel fp16 算术 bit 级一致
    w_np = np.random.choice(
        [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        size=(K, N),
    )
    w_packed = pack_fp4(w_np)  # uint8 [K, N/2]
    scale = np.array([0.5, 1.0, 2.0, 4.0] * (G * N // 4), dtype=np.float16).reshape(
        G, N
    )
    x = torch.tensor(
        [0.5, -0.5, 1.0, -1.0] * (M * K // 4), dtype=torch.float16
    ).reshape(M, K)

    wd = w_np.reshape(G, gs, N) * scale.astype(np.float64)[:, None, :]
    y_golden = x.numpy().astype(np.float64) @ wd.reshape(K, N)

    weight = torch.from_numpy(w_packed).npu()
    out_weight, out_scale, _, _ = torch.ops.npu.npu_weight_quant_preprocess(
        weight, torch.from_numpy(scale).npu(), FP16, FP4, FP16, None, None, None, gs
    )
    print(
        f"  out_weight: {out_weight.shape} format={torch_npu.get_npu_format(out_weight)}"
    )

    y = torch.ops.npu.npu_weight_quant_batchmatmul(
        x.npu(), out_weight, out_scale, antiquant_group_size=gs, weight_dtype=FP4
    )
    return compare(tag, y_golden, y.cpu().float().numpy())


def test_mx(M=16, K=256, N=128):
    tag = "MX gs=32"
    print(f"\n=== {tag} ===")
    gs = 32
    w_np = np.random.choice(
        [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        size=(K, N),
    )
    w_packed = pack_fp4(w_np)
    # MX scale 约定（与 wqbmmv2 MX kernel 一致）：2D [G=K/32, N] 连续 E8M0（真实 torch dtype float8_e8m0fnu）
    G32 = K // gs
    scale_val = np.array(
        [0x7F, 0x80, 0x7E, 0x81] * (G32 * N // 4), dtype=np.uint8
    ).reshape(G32, N)
    scale = torch.from_numpy(scale_val.copy()).view(torch.float8_e8m0fnu).npu()
    print("  scale view:", scale.shape, scale.stride())

    x = torch.tensor(
        [0.5, -0.5, 1.0, -1.0] * (M * K // 4), dtype=torch.float16
    ).reshape(M, K)
    # golden: y[m,n] = sum_k x[m,k] * w[k,n] * scale[k//32, n]
    sv = e8m0_decode(scale_val)  # [G32, N]
    wd = w_np.reshape(G32, gs, N) * sv[:, None, :]
    y_golden = x.numpy().astype(np.float64) @ wd.reshape(K, N)

    weight = torch.from_numpy(w_packed).npu()
    out_weight, out_scale, _, _ = torch.ops.npu.npu_weight_quant_preprocess(
        weight, scale, FP16, FP4, E8M0, None, None, None, gs
    )
    print(
        f"  out_weight: {out_weight.shape} format={torch_npu.get_npu_format(out_weight)}"
    )

    y = torch.ops.npu.npu_weight_quant_batchmatmul(
        x.npu(), out_weight, out_scale, antiquant_group_size=gs, weight_dtype=FP4
    )
    return compare(tag, y_golden, y.cpu().float().numpy())


def test_negative():
    print("\n=== negative cases ===")
    K, N = 256, 128
    w_np = np.ones((K, N))
    w_packed = pack_fp4(w_np)
    weight = torch.from_numpy(w_packed).npu()
    scale_pc = torch.ones(N, dtype=torch.float16).npu()
    scale_pg = torch.ones(K // 64, N, dtype=torch.float16).npu()
    ok = True

    def expect_err(fn, name):
        nonlocal ok
        try:
            fn()
            print(f"  {name}: NOT rejected, FAIL")
            ok = False
        except Exception:
            print(f"  {name}: rejected as expected PASS")

    # FP4 per-channel 不支持（judge 不命中应报错）
    expect_err(
        lambda: torch.ops.npu.npu_weight_quant_preprocess(
            weight, scale_pc, FP16, FP4, FP16, None, None, None, 0
        ),
        "neg_fp4_perchannel",
    )
    # gs 不整除 K
    expect_err(
        lambda: torch.ops.npu.npu_weight_quant_preprocess(
            weight, scale_pg, FP16, FP4, FP16, None, None, None, 100
        ),
        "neg_gs_not_divide",
    )
    # 转置 weight 拒绝（A16F4 仅非转置）
    w_t = torch.from_numpy(np.ascontiguousarray(w_packed.T)).npu().t()
    expect_err(
        lambda: torch.ops.npu.npu_weight_quant_preprocess(
            w_t, scale_pg, FP16, FP4, FP16, None, None, None, 64
        ),
        "neg_trans_weight",
    )
    return ok


def main():
    all_ok = True
    all_ok &= test_pergroup(16, 256, 128, 64)
    all_ok &= test_pergroup(16, 512, 256, 128)
    all_ok &= test_mx(16, 256, 128)
    all_ok &= test_negative()
    print("\n=== ALL A16F4 TESTS PASSED ===" if all_ok else "\n=== SOME FAILED ===")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
