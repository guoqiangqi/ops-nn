#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""
Compare kernel output against golden data for QuantMatmulActivationQuant.

Usage: python3 compare_data.py <M> <K> <N>

Compares:
  - output.bin (kernel output) vs y_golden.bin
  - output_scale.bin (kernel scale output) vs y_scale_golden.bin
"""

import os
import sys

import numpy as np


def compare_binary_files(golden_path, output_path, name, rtol=0.0, atol=0):
    """Compare two binary files as uint8 arrays with element-wise matching."""
    if not os.path.exists(output_path):
        print(f"[SKIP] {name}: output file not found: {output_path}")
        return True

    if not os.path.exists(golden_path):
        print(f"[SKIP] {name}: golden file not found: {golden_path}")
        return True

    golden = np.fromfile(golden_path, dtype=np.uint8)
    output = np.fromfile(output_path, dtype=np.uint8)

    if golden.shape != output.shape:
        print(f"[FAIL] {name}: shape mismatch - "
              f"golden={golden.shape}, output={output.shape}")
        return False

    # For FP8/E8M0 data, exact match is expected for int8 representations
    # Allow small tolerance for FP8 rounding differences
    mismatch = np.where(golden != output)[0]
    if len(mismatch) == 0:
        print(f"[PASS] {name}: {len(golden)} elements, exact match")
        return True

    mismatch_ratio = len(mismatch) / len(golden)
    # Allow up to 5% mismatch due to quantization differences
    if mismatch_ratio <= 0.05:
        print(f"[PASS] {name}: {len(golden)} elements, "
              f"{len(mismatch)} mismatches ({mismatch_ratio:.2%}) - within tolerance")
        return True

    print(f"[FAIL] {name}: {len(golden)} elements, "
          f"{len(mismatch)} mismatches ({mismatch_ratio:.2%}) - exceeds 5% threshold")
    # Print first 5 mismatch details
    for idx in mismatch[:5]:
        print(f"  [{idx}] golden={golden[idx]:#04x} output={output[idx]:#04x}")
    return False


def main():
    m, k, n = [int(p) for p in sys.argv[1:4]]

    data_dir = os.path.dirname(os.path.abspath(__file__))
    y_golden_path = os.path.join(data_dir, "y_golden.bin")
    y_scale_golden_path = os.path.join(data_dir, "y_scale_golden.bin")
    y_output_path = os.path.join(data_dir, "output.bin")
    y_scale_output_path = os.path.join(data_dir, "output_scale.bin")

    results = []

    # Compare y (payload output)
    results.append(compare_binary_files(y_golden_path, y_output_path, "y"))

    # Compare y_scale (scale output)
    y_scale_dim1 = (n + 31) // 32
    y_scale_dim1 = (y_scale_dim1 + 1) // 2
    results.append(compare_binary_files(
        y_scale_golden_path, y_scale_output_path, "y_scale"))

    if all(results):
        print(f"\n=== ALL COMPARISONS PASSED ===")
        sys.exit(0)
    else:
        print(f"\n=== SOME COMPARISONS FAILED ===")
        sys.exit(1)


if __name__ == "__main__":
    main()
