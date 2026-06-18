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
"""Generate input + golden data for the fast Hadamard transform family.

The reference functions match the pto-kernels validated references (same fp16
stage layout for the transform; per-row symmetric int4 quant for the dynamic
variant), so the goldens here are the same ones pto asserts against.
"""
import math
import os

import numpy as np

# Correctness shape (must match CB/CN in src/main.cpp).
BATCH = 8
N = 4096          # transform length (last dim), power of two
HADAMARD_N = N    # dynamic op uses whole-row Hadamard here
SEED = 0


def hadamard_matrix_fp16(n):
    """Normalized n x n Sylvester-Hadamard matrix (orthonormal rotation).

    Used as the `rotation` input of the RotateQuant apples-to-apples baseline in
    runner.cpp (matmul-based Hadamard rotate + int8 dynamic quant). Normalizing by
    1/sqrt(n) makes it the same orthonormal rotation our FHT applies (which folds
    1/sqrt(N) into the dynamic-quant scale), so the two are comparing the same math.
    """
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return (h / math.sqrt(n)).astype(np.float16)


def hadamard_ref_fp16(x):
    """FHT with the same fp16 stage layout as the kernel (bit-exact reference)."""
    x = x.copy()
    n = x.shape[-1]
    n_half = n // 2
    for _ in range(int(math.log2(n))):
        even = x[:, 0::2].copy()
        odd = x[:, 1::2].copy()
        x[:, :n_half] = (even + odd).astype(np.float16)
        x[:, n_half:] = (even - odd).astype(np.float16)
    return x


def pack_int4(q):
    """Pack signed int4 pairs into bytes: even index -> low nibble, odd -> high."""
    low = q[:, 0::2] & 0xF
    high = (q[:, 1::2] & 0xF) << 4
    return (low | high).astype(np.int8)


def static_quant_ref(x, scale=1.0, q_offset=0.0):
    """Uniform symmetric int4 quant of H(x): round(H(x)*scale + offset)."""
    h = hadamard_ref_fp16(x).astype(np.float32)
    q = np.round(h * scale + q_offset).clip(-8, 7).astype(np.int8)
    return pack_int4(q)


def dynamic_quant_ref(x, hadamard_n):
    """Per-row symmetric int4 quant (mirrors pto _dynamic_quant_ref)."""
    batch, full_n = x.shape
    num_blocks = full_n // hadamard_n
    inv_sqrt = 1.0 / math.sqrt(hadamard_n)
    reshaped = x.reshape(batch * num_blocks, hadamard_n).astype(np.float16)
    transformed = hadamard_ref_fp16(reshaped).reshape(batch, full_n).astype(np.float32)
    max_abs = np.abs(transformed).max(axis=-1)
    scale = np.clip(max_abs * inv_sqrt / 7.0, 1e-6, None).astype(np.float32)
    inv_scale = 7.0 / np.clip(max_abs, 1e-6, None)
    q = np.round(transformed * inv_scale[:, None]).clip(-8, 7).astype(np.int8)
    return pack_int4(q), scale


def main():
    np.random.seed(SEED)
    os.makedirs("input", exist_ok=True)
    os.makedirs("output", exist_ok=True)

    x = np.random.randn(BATCH, N).astype(np.float16)
    x.tofile("./input/x.bin")

    hadamard_ref_fp16(x).tofile("./output/golden_fht.bin")
    static_quant_ref(x).tofile("./output/golden_quant.bin")
    packed, scale = dynamic_quant_ref(x, HADAMARD_N)
    packed.tofile("./output/golden_dyn.bin")
    scale.tofile("./output/golden_dyn_scale.bin")

    # Square Hadamard rotation matrices for the RotateQuant baseline timed in
    # RunPerf (K=N=n). Must cover the RunPerf perf grid and stay within RotateQuant's
    # K<=1024 / N>=128 limits.
    for hn in (128, 256, 512, 1024):
        hadamard_matrix_fp16(hn).tofile(f"./input/hadamard_{hn}.bin")


if __name__ == "__main__":
    main()
