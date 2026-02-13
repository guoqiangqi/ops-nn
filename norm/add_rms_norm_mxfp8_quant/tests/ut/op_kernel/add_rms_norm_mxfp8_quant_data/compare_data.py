#!/usr/bin/python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""
Result comparison script for AddRmsNormMxfp8Quant operator.

Compares the three outputs:
    y       - MXFP8 quantized data (fp8, stored as uint8)
    y_scale - MXFP8 scale (float8_e8m0, stored as uint8)
    x       - residual output (bf16 or fp16)

Usage:
    python compare_data.py <x_dtype> <dst_type>

    x_dtype:  "float16" or "bfloat16"
    dst_type: "e4m3" or "e5m2"

File naming convention:
    Golden files:  {dtype}_{dst_type}_golden_y.bin, _golden_y_scale.bin, _golden_x.bin
    Output files:  {dtype}_{dst_type}_output_y.bin, _output_y_scale.bin, _output_x.bin
"""

import sys
import os
import math
import numpy as np

try:
    import tensorflow as tf
    bf16_np = tf.bfloat16.as_numpy_dtype
    HAS_TF = True
except ImportError:
    HAS_TF = False

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

curr_dir = os.path.dirname(os.path.realpath(__file__))


# ---------------------------------------------------------------------------
# FP8 decode helpers
# ---------------------------------------------------------------------------
def fp8_e4m3_to_float(val):
    """Convert fp8_e4m3fn uint8 to float."""
    sign = (val >> 7) & 1
    exp = (val >> 3) & 0xF
    man = val & 0x7
    if exp == 0xF and man == 0x7:
        return float('nan')
    if exp == 0:
        result = (man / 8.0) * (2.0 ** (-6))
    else:
        result = (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    return -result if sign else result


def fp8_e5m2_to_float(val):
    """Convert fp8_e5m2 uint8 to float."""
    sign = (val >> 7) & 1
    exp = (val >> 2) & 0x1F
    man = val & 0x3
    if exp == 0x1F:
        if man == 0:
            return float('-inf') if sign else float('inf')
        return float('nan')
    if exp == 0:
        result = (man / 4.0) * (2.0 ** (-14))
    else:
        result = (1.0 + man / 4.0) * (2.0 ** (exp - 15))
    return -result if sign else result


def e8m0_to_float(val):
    """Convert float8_e8m0 uint8 to float."""
    if val == 0xFF:
        return float('nan')
    if val == 0x00:
        return 2.0 ** (-127)
    return 2.0 ** (int(val) - 127)


# ---------------------------------------------------------------------------
# Comparison functions
# ---------------------------------------------------------------------------
def compare_fp8_data(golden_file, output_file, dst_type, tolerance_ratio=0.02):
    """
    Compare fp8 quantized data (y output).

    Since fp8 has very limited precision, we compare in two ways:
    1. Exact match ratio (byte-level)
    2. Value-level comparison after decoding to float

    Args:
        golden_file: path to golden y data (uint8)
        output_file: path to output y data (uint8)
        dst_type: "e4m3" or "e5m2"
        tolerance_ratio: allowed fraction of mismatches

    Returns:
        (passed, exact_match_ratio, value_mismatch_ratio)
    """
    golden = np.fromfile(golden_file, dtype=np.uint8)
    output = np.fromfile(output_file, dtype=np.uint8)

    # Truncate to same length
    min_len = min(len(golden), len(output))
    golden = golden[:min_len]
    output = output[:min_len]

    if min_len == 0:
        print("  WARNING: empty data for y comparison")
        return False, 0.0, 1.0

    # Exact byte match
    exact_match = np.sum(golden == output)
    exact_ratio = exact_match / min_len

    # Value-level comparison: decode to float and check closeness
    decode_fn = fp8_e4m3_to_float if dst_type == "e4m3" else fp8_e5m2_to_float

    # For large arrays, sample comparison
    if min_len > 10000:
        indices = np.random.choice(min_len, 10000, replace=False)
    else:
        indices = np.arange(min_len)

    mismatch_count = 0
    for idx in indices:
        g_val = decode_fn(int(golden[idx]))
        o_val = decode_fn(int(output[idx]))

        if math.isnan(g_val) and math.isnan(o_val):
            continue
        if math.isnan(g_val) or math.isnan(o_val):
            mismatch_count += 1
            continue

        # Allow +/- 1 ULP difference (fp8 is very coarse)
        if golden[idx] != output[idx]:
            # Check if within 1 ULP
            diff = abs(int(golden[idx]) - int(output[idx]))
            if diff > 1:
                mismatch_count += 1

    value_mismatch_ratio = mismatch_count / len(indices)
    passed = (value_mismatch_ratio <= tolerance_ratio)

    return passed, exact_ratio, value_mismatch_ratio


def compare_e8m0_scale(golden_file, output_file, tolerance_ratio=0.01):
    """
    Compare float8_e8m0 scale data (y_scale output).

    E8M0 is a pure exponent format, so comparison is exact byte-level.
    Allow small tolerance for edge cases.

    Returns:
        (passed, exact_match_ratio)
    """
    golden = np.fromfile(golden_file, dtype=np.uint8)
    output = np.fromfile(output_file, dtype=np.uint8)

    min_len = min(len(golden), len(output))
    golden = golden[:min_len]
    output = output[:min_len]

    if min_len == 0:
        print("  WARNING: empty data for y_scale comparison")
        return False, 0.0

    # Exact match
    exact_match = np.sum(golden == output)
    exact_ratio = exact_match / min_len

    # Allow +/- 1 in exponent for borderline cases
    mismatch_count = 0
    for i in range(min_len):
        if golden[i] != output[i]:
            g = int(golden[i])
            o = int(output[i])
            # NaN check
            if g == 0xFF or o == 0xFF:
                if g != o:
                    mismatch_count += 1
                continue
            if abs(g - o) > 1:
                mismatch_count += 1

    approx_mismatch_ratio = mismatch_count / min_len
    passed = (approx_mismatch_ratio <= tolerance_ratio)

    return passed, exact_ratio


def compare_residual(golden_file, output_file, x_dtype_str, precision=None):
    """
    Compare residual output (x = x1 + x2).

    Returns:
        (passed, mismatch_ratio)
    """
    if x_dtype_str == "float16":
        np_dtype = np.float16
        if precision is None:
            precision = 1e-3
    elif x_dtype_str in ("bfloat16", "bf16"):
        if HAS_TF:
            np_dtype = bf16_np
        else:
            np_dtype = np.uint16  # Read as raw bits
        if precision is None:
            precision = 1e-2
    else:
        np_dtype = np.float32
        if precision is None:
            precision = 1e-5

    golden = np.fromfile(golden_file, dtype=np_dtype)
    output = np.fromfile(output_file, dtype=np_dtype)

    min_len = min(len(golden), len(output))
    golden = golden[:min_len]
    output = output[:min_len]

    if min_len == 0:
        print("  WARNING: empty data for residual comparison")
        return False, 1.0

    if np_dtype == np.uint16:
        # BF16 as raw bits - compare exact
        exact_match = np.sum(golden == output)
        mismatch_ratio = 1.0 - (exact_match / min_len)
    else:
        # Float comparison
        golden_f32 = golden.astype(np.float32)
        output_f32 = output.astype(np.float32)
        diff_res = np.isclose(golden_f32, output_f32, rtol=precision, atol=1e-8, equal_nan=True)
        mismatch_count = np.sum(~diff_res)
        mismatch_ratio = mismatch_count / min_len

    passed = (mismatch_ratio <= 0.01)  # Allow 1% mismatch
    return passed, mismatch_ratio


# ---------------------------------------------------------------------------
# Main comparison driver
# ---------------------------------------------------------------------------
def compare_all(x_dtype_str, dst_type_str):
    """Run all comparisons for a given dtype/dst_type combination."""
    prefix = f"{x_dtype_str}_{dst_type_str}"

    golden_y = os.path.join(curr_dir, f"{prefix}_golden_y.bin")
    golden_y_scale = os.path.join(curr_dir, f"{prefix}_golden_y_scale.bin")
    golden_x = os.path.join(curr_dir, f"{prefix}_golden_x.bin")

    output_y = os.path.join(curr_dir, f"{prefix}_output_y.bin")
    output_y_scale = os.path.join(curr_dir, f"{prefix}_output_y_scale.bin")
    output_x = os.path.join(curr_dir, f"{prefix}_output_x.bin")

    all_passed = True

    # Check file existence
    for f in [golden_y, golden_y_scale, golden_x, output_y, output_y_scale, output_x]:
        if not os.path.exists(f):
            print(f"ERROR: File not found: {f}")
            all_passed = False

    if not all_passed:
        print("FAILED! Missing files.")
        return False

    print(f"\n{'='*60}")
    print(f"Comparing: {x_dtype_str} input, fp8_{dst_type_str} output")
    print(f"{'='*60}")

    # 1. Compare y (fp8 quantized data)
    print("\n[1] Comparing y (fp8 quantized data)...")
    y_passed, y_exact, y_mismatch = compare_fp8_data(
        golden_y, output_y, dst_type_str)
    print(f"  Exact byte match ratio: {y_exact:.4f}")
    print(f"  Value mismatch ratio (>1 ULP): {y_mismatch:.4f}")
    if y_passed:
        print("  Result: PASSED")
    else:
        print("  Result: FAILED")
        # Print sample mismatches
        golden_data = np.fromfile(golden_y, dtype=np.uint8)
        output_data = np.fromfile(output_y, dtype=np.uint8)
        min_len = min(len(golden_data), len(output_data))
        decode_fn = fp8_e4m3_to_float if dst_type_str == "e4m3" else fp8_e5m2_to_float
        diff_indices = np.where(golden_data[:min_len] != output_data[:min_len])[0]
        for idx in diff_indices[:5]:
            g = decode_fn(int(golden_data[idx]))
            o = decode_fn(int(output_data[idx]))
            print(f"    index {idx}: golden=0x{golden_data[idx]:02x}({g:.4f}) "
                  f"output=0x{output_data[idx]:02x}({o:.4f})")
    all_passed &= y_passed

    # 2. Compare y_scale (e8m0 scale)
    print("\n[2] Comparing y_scale (float8_e8m0 scale)...")
    scale_passed, scale_exact = compare_e8m0_scale(golden_y_scale, output_y_scale)
    print(f"  Exact byte match ratio: {scale_exact:.4f}")
    if scale_passed:
        print("  Result: PASSED")
    else:
        print("  Result: FAILED")
        golden_data = np.fromfile(golden_y_scale, dtype=np.uint8)
        output_data = np.fromfile(output_y_scale, dtype=np.uint8)
        min_len = min(len(golden_data), len(output_data))
        diff_indices = np.where(golden_data[:min_len] != output_data[:min_len])[0]
        for idx in diff_indices[:5]:
            g = e8m0_to_float(int(golden_data[idx]))
            o = e8m0_to_float(int(output_data[idx]))
            print(f"    index {idx}: golden=0x{golden_data[idx]:02x}({g:.6e}) "
                  f"output=0x{output_data[idx]:02x}({o:.6e})")
    all_passed &= scale_passed

    # 3. Compare x (residual)
    print("\n[3] Comparing x (residual output)...")
    x_passed, x_mismatch = compare_residual(golden_x, output_x, x_dtype_str)
    print(f"  Mismatch ratio: {x_mismatch:.6f}")
    if x_passed:
        print("  Result: PASSED")
    else:
        print("  Result: FAILED")
    all_passed &= x_passed

    # Summary
    print(f"\n{'='*60}")
    if all_passed:
        print(f"OVERALL: PASSED ({x_dtype_str} + fp8_{dst_type_str})")
    else:
        print(f"OVERALL: FAILED ({x_dtype_str} + fp8_{dst_type_str})")
    print(f"{'='*60}")

    return all_passed


def process(x_dtype_str, dst_type_str="e4m3"):
    """Entry point for comparison."""
    return compare_all(x_dtype_str, dst_type_str)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python compare_data.py <x_dtype> <dst_type>")
        print("  x_dtype:  'float16' or 'bfloat16'")
        print("  dst_type: 'e4m3' or 'e5m2'")
        sys.exit(1)

    x_dtype = sys.argv[1]
    dst_type = sys.argv[2]
    passed = process(x_dtype, dst_type)
    sys.exit(0 if passed else 1)
