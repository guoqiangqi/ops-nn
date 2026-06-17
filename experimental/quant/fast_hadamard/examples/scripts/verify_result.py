#!/usr/bin/python3
# coding=utf-8
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Verify fast Hadamard family outputs against the goldens from gen_data.py.

Criteria mirror pto-kernels' own tests:
  - standard FHT: same fp16 staged reference, near-exact (tiny error ratio).
  - int4 quant / dynamic: unpacked-int4 cosine > 0.99 (+ dynamic scale diff < 0.01).
"""
import sys

import numpy as np

N = 4096  # must match gen_data.py


def unpack_int4(packed, n):
    u = packed.astype(np.int16)
    u = np.where(u < 0, u + 256, u)
    low = (u & 0xF).astype(np.int8)
    high = ((u >> 4) & 0xF).astype(np.int8)
    low = np.where(low >= 8, low - 16, low)
    high = np.where(high >= 8, high - 16, high)
    out = np.empty((packed.shape[0], n), dtype=np.int8)
    out[:, 0::2] = low
    out[:, 1::2] = high
    return out


def cosine(a, b):
    a = a.reshape(-1).astype(np.float64)
    b = b.reshape(-1).astype(np.float64)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 1.0


def check_fht():
    out = np.fromfile("./output/out_fht.bin", dtype=np.float16).astype(np.float32)
    golden = np.fromfile("./output/golden_fht.bin", dtype=np.float16).astype(np.float32)
    close = np.isclose(out, golden, rtol=1e-2, atol=1e-2)
    ratio = 1.0 - close.mean()
    max_diff = np.abs(out - golden).max()
    ok = ratio <= 1e-3
    print(f"[fast_hadamard]          error_ratio={ratio:.6f} max_diff={max_diff:.4f} -> {'PASS' if ok else 'FAIL'}")
    return ok


def check_quant():
    out = np.fromfile("./output/out_quant.bin", dtype=np.int8).reshape(-1, N // 2)
    golden = np.fromfile("./output/golden_quant.bin", dtype=np.int8).reshape(-1, N // 2)
    cos = cosine(unpack_int4(out, N), unpack_int4(golden, N))
    ok = cos > 0.99
    print(f"[fast_hadamard_quant]    cosine={cos:.6f} -> {'PASS' if ok else 'FAIL'}")
    return ok


def check_dynamic():
    out = np.fromfile("./output/out_dyn.bin", dtype=np.int8).reshape(-1, N // 2)
    golden = np.fromfile("./output/golden_dyn.bin", dtype=np.int8).reshape(-1, N // 2)
    cos = cosine(unpack_int4(out, N), unpack_int4(golden, N))
    s_out = np.fromfile("./output/out_dyn_scale.bin", dtype=np.float32)
    s_golden = np.fromfile("./output/golden_dyn_scale.bin", dtype=np.float32)
    scale_diff = np.abs(s_out - s_golden).max()
    ok = cos > 0.99 and scale_diff < 0.01
    print(f"[fast_hadamard_dynamic]  cosine={cos:.6f} scale_diff={scale_diff:.6f} -> {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    results = [check_fht(), check_quant(), check_dynamic()]
    if all(results):
        print("test pass")
        sys.exit(0)
    print("[ERROR] result error")
    sys.exit(1)
