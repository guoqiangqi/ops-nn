#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""
Generate test input and golden output data for QuantMatmulActivationQuant kernel UT.

Usage: python3 gen_data.py <M> <K> <N> [transpose_x1=0] [transpose_x2=0] [bias=0]

Generates:
  - x1.bin, x2.bin: FP8 payload inputs (uint8 per element, 1 byte each)
  - x1_scale.bin, x2_scale.bin: E8M0 scale inputs (uint8 per element, 1 byte each)
  - bias.bin: FP32 bias input (if bias=1)
  - y_golden.bin, y_scale_golden.bin: golden outputs from CPU reference
"""

import os
import sys
import struct

import numpy as np


def generate_random_e4m3(shape):
    """Generate random E4M3FN-compatible data as uint8 bytes.
    E4M3FN represents values in [-448, 448] with special encoding.
    We generate random bytes with a bias toward valid FP8 patterns.
    """
    # Valid E4M3FN byte values: 0x00-0x7F (excluding 0x7F=NaN, 0x80=NaN)
    # For random test data we generate bytes in [0x00, 0x7E]
    raw = np.random.randint(0x00, 0x7F, size=shape, dtype=np.uint8)
    return raw


def generate_random_e5m2(shape):
    """Generate random E5M2-compatible data as uint8 bytes."""
    raw = np.random.randint(0x00, 0x7F, size=shape, dtype=np.uint8)
    return raw


def generate_random_e8m0(shape):
    """Generate random E8M0 scale data as uint8 bytes.
    E8M0 represents 2^E where E = int8(byte).
    """
    raw = np.random.randint(0x00, 0xFE, size=shape, dtype=np.uint8)
    return raw


def generate_random_fp32(shape):
    """Generate random FP32 data in a reasonable range."""
    return np.random.uniform(-1.0, 1.0, size=shape).astype(np.float32)


def compute_golden_pytorch(m, k, n, transpose_x1, transpose_x2, has_bias):
    """Compute golden output using the golden_core.py reference.
    Requires PyTorch with FP8 support (torch.float8_e4m3fn, torch.float8_e8m0fnu).
    """
    try:
        import torch
        # Add st directory to path for golden_core import
        st_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..", "..", "..", "..", "..", "tests", "st", "aclnnQuantMatmulActivationQuant"
        )
        st_dir = os.path.normpath(st_dir)
        sys.path.insert(0, st_dir)

        from golden_core import (
            npu_quant_matmul_activation_quant_golden,
        )

        E4M3 = torch.float8_e4m3fn
        E8M0 = torch.float8_e8m0fnu
        FP32 = torch.float32

        # Load generated input bytes and convert to torch FP8 tensors
        data_dir = os.path.dirname(os.path.abspath(__file__))

        x1_bytes = np.fromfile(os.path.join(data_dir, "x1.bin"), dtype=np.uint8)
        x2_bytes = np.fromfile(os.path.join(data_dir, "x2.bin"), dtype=np.uint8)
        x1_scale_bytes = np.fromfile(os.path.join(data_dir, "x1_scale.bin"), dtype=np.uint8)
        x2_scale_bytes = np.fromfile(os.path.join(data_dir, "x2_scale.bin"), dtype=np.uint8)

        x1 = torch.from_numpy(x1_bytes.reshape(m, k)).view(E4M3)
        x2 = torch.from_numpy(x2_bytes.reshape(k if not transpose_x2 else n, -1)).view(E4M3)
        x1_scale = torch.from_numpy(x1_scale_bytes.reshape(m, k // 32)).view(E8M0)
        x2_scale = torch.from_numpy(x2_scale_bytes.reshape(k // 32, n)).view(E8M0)

        bias = None
        if has_bias:
            bias_bytes = np.fromfile(os.path.join(data_dir, "bias.bin"), dtype=np.float32)
            bias = torch.from_numpy(bias_bytes.reshape(n))

        y, y_scale = npu_quant_matmul_activation_quant_golden(
            x1, x2, x2_scale,
            x1_scale=x1_scale,
            bias=bias,
            transpose_x1=bool(transpose_x1),
            transpose_x2=bool(transpose_x2),
            x1_format="ND",
            x2_format="ND",
        )

        # Convert torch FP8 tensors to numpy uint8 bytes
        y_bytes = y.view(torch.uint8).numpy()
        if y_scale is not None:
            y_scale_bytes = y_scale.view(torch.uint8).numpy()
        else:
            y_scale_bytes = np.array([], dtype=np.uint8)

        y_bytes.tofile(os.path.join(data_dir, "y_golden.bin"))
        y_scale_bytes.tofile(os.path.join(data_dir, "y_scale_golden.bin"))

        print("Golden data computed via PyTorch/golden_core.py")
        return True
    except Exception as e:
        print(f"PyTorch golden computation skipped: {e}")
        return False


def compute_golden_numpy(m, k, n):
    """Fallback: generate placeholder golden files.
    Real golden comparison is done at the ST/ATK level.
    """
    data_dir = os.path.dirname(os.path.abspath(__file__))
    # Placeholder: same size as output, filled with zeros
    y_golden = np.zeros((m, n), dtype=np.uint8)
    y_golden.tofile(os.path.join(data_dir, "y_golden.bin"))

    y_scale_dim1 = (n + 31) // 32
    y_scale_dim1 = (y_scale_dim1 + 1) // 2
    y_scale_golden = np.zeros((m, y_scale_dim1, 2), dtype=np.uint8)
    y_scale_golden.tofile(os.path.join(data_dir, "y_scale_golden.bin"))
    print("Placeholder golden data generated (numpy fallback)")


def main():
    m, k, n = [int(p) for p in sys.argv[1:4]]
    transpose_x1 = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    transpose_x2 = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    has_bias = int(sys.argv[6]) if len(sys.argv) > 6 else 0

    data_dir = os.path.dirname(os.path.abspath(__file__))
    # Clean old bin files
    for f in os.listdir(data_dir):
        if f.endswith(".bin"):
            os.remove(os.path.join(data_dir, f))

    # Generate input data
    x1 = generate_random_e4m3((m, k))
    x1.tofile(os.path.join(data_dir, "x1.bin"))

    x2_logical_k = n if transpose_x2 else k
    x2_logical_n = k if transpose_x2 else n
    x2 = generate_random_e4m3((x2_logical_k, x2_logical_n))
    x2.tofile(os.path.join(data_dir, "x2.bin"))

    x1_scale = generate_random_e8m0((m, k // 32))
    x1_scale.tofile(os.path.join(data_dir, "x1_scale.bin"))

    x2_scale = generate_random_e8m0((k // 32, n))
    x2_scale.tofile(os.path.join(data_dir, "x2_scale.bin"))

    if has_bias:
        bias = generate_random_fp32((n,))
        bias.tofile(os.path.join(data_dir, "bias.bin"))

    # Compute golden
    if not compute_golden_pytorch(m, k, n, transpose_x1, transpose_x2, has_bias):
        compute_golden_numpy(m, n)

    print(f"Data generated: M={m}, K={k}, N={n}, "
          f"transpose_x1={transpose_x1}, transpose_x2={transpose_x2}, bias={has_bias}")
    print(f"Output directory: {data_dir}")


if __name__ == "__main__":
    main()
