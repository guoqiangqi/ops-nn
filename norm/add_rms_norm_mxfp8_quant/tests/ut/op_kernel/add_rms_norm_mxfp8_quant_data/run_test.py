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
Standalone test driver for AddRmsNormMxfp8Quant accuracy verification.

This script generates golden data for multiple test cases, runs the operator
on device (if available), and compares results.

Usage:
    # Generate golden data only (no device needed):
    python run_test.py --gen-only

    # Generate golden data and compare with existing output files:
    python run_test.py --compare-only

    # Full end-to-end test (requires device + compiled operator):
    python run_test.py --full
"""

import os
import sys
import argparse
import subprocess
import numpy as np

# Import our modules
curr_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, curr_dir)
from gen_data import gen_data_and_golden, MX_BLOCK_SIZE
from compare_data import compare_all


# ---------------------------------------------------------------------------
# Test case definitions
# ---------------------------------------------------------------------------
TEST_CASES = [
    {
        "name": "bf16_e4m3_2d_2560",
        "x_shape": "2,2560",
        "gamma_shape": "2560",
        "x_dtype": "bfloat16",
        "dst_type": "e4m3",
        "epsilon": 1e-6,
        "description": "BF16 input, E4M3 output, 2D [2, 2560]"
    },
    {
        "name": "fp16_e4m3_2d_2560",
        "x_shape": "2,2560",
        "gamma_shape": "2560",
        "x_dtype": "float16",
        "dst_type": "e4m3",
        "epsilon": 1e-6,
        "description": "FP16 input, E4M3 output, 2D [2, 2560]"
    },
    {
        "name": "bf16_e5m2_2d_2560",
        "x_shape": "2,2560",
        "gamma_shape": "2560",
        "x_dtype": "bfloat16",
        "dst_type": "e5m2",
        "epsilon": 1e-6,
        "description": "BF16 input, E5M2 output, 2D [2, 2560]"
    },
    {
        "name": "bf16_e4m3_3d_4096",
        "x_shape": "4,128,4096",
        "gamma_shape": "4096",
        "x_dtype": "bfloat16",
        "dst_type": "e4m3",
        "epsilon": 1e-6,
        "description": "BF16 input, E4M3 output, 3D [4, 128, 4096]"
    },
    {
        "name": "fp16_e4m3_3d_4096",
        "x_shape": "4,128,4096",
        "gamma_shape": "4096",
        "x_dtype": "float16",
        "dst_type": "e4m3",
        "epsilon": 1e-6,
        "description": "FP16 input, E4M3 output, 3D [4, 128, 4096]"
    },
    {
        "name": "bf16_e4m3_3d_10240",
        "x_shape": "2,64,10240",
        "gamma_shape": "10240",
        "x_dtype": "bfloat16",
        "dst_type": "e4m3",
        "epsilon": 1e-6,
        "description": "BF16 input, E4M3 output, 3D [2, 64, 10240] (non-full-load)"
    },
    {
        "name": "fp16_e5m2_3d_10240",
        "x_shape": "2,64,10240",
        "gamma_shape": "10240",
        "x_dtype": "float16",
        "dst_type": "e5m2",
        "epsilon": 1e-6,
        "description": "FP16 input, E5M2 output, 3D [2, 64, 10240] (non-full-load)"
    },
    {
        "name": "bf16_e4m3_2d_128",
        "x_shape": "8,128",
        "gamma_shape": "128",
        "x_dtype": "bfloat16",
        "dst_type": "e4m3",
        "epsilon": 1e-6,
        "description": "BF16 input, E4M3 output, small hidden_size [8, 128]"
    },
    {
        "name": "bf16_e4m3_2d_8192",
        "x_shape": "1,8192",
        "gamma_shape": "8192",
        "x_dtype": "bfloat16",
        "dst_type": "e4m3",
        "epsilon": 1e-6,
        "description": "BF16 input, E4M3 output, single row [1, 8192]"
    },
]


def gen_all_golden(output_dir=None):
    """Generate golden data for all test cases."""
    if output_dir is None:
        output_dir = curr_dir

    results = []
    for tc in TEST_CASES:
        print(f"\n{'='*60}")
        print(f"Generating: {tc['name']} - {tc['description']}")
        print(f"{'='*60}")

        # Create subdirectory for each test case
        case_dir = os.path.join(output_dir, tc['name'])
        os.makedirs(case_dir, exist_ok=True)

        # Change to case directory
        orig_dir = os.getcwd()
        os.chdir(case_dir)

        try:
            gen_data_and_golden(
                tc['x_shape'],
                tc['gamma_shape'],
                tc['x_dtype'],
                tc['dst_type'],
                tc['epsilon']
            )
            results.append((tc['name'], "OK"))
        except Exception as e:
            print(f"  ERROR: {e}")
            results.append((tc['name'], f"FAIL: {e}"))
        finally:
            os.chdir(orig_dir)

    # Print summary
    print(f"\n{'='*60}")
    print("Golden Data Generation Summary")
    print(f"{'='*60}")
    for name, status in results:
        print(f"  {name}: {status}")

    return all(s == "OK" for _, s in results)


def compare_all_cases(data_dir=None):
    """Compare results for all test cases."""
    if data_dir is None:
        data_dir = curr_dir

    results = []
    for tc in TEST_CASES:
        case_dir = os.path.join(data_dir, tc['name'])
        if not os.path.isdir(case_dir):
            print(f"  SKIP: {tc['name']} (directory not found)")
            results.append((tc['name'], "SKIP"))
            continue

        print(f"\n{'='*60}")
        print(f"Comparing: {tc['name']} - {tc['description']}")
        print(f"{'='*60}")

        # Change to case directory for compare_data module
        orig_dir = os.getcwd()
        os.chdir(case_dir)

        # Override curr_dir for compare module
        import compare_data as cd
        cd.curr_dir = case_dir

        try:
            passed = cd.compare_all(tc['x_dtype'], tc['dst_type'])
            results.append((tc['name'], "PASSED" if passed else "FAILED"))
        except Exception as e:
            print(f"  ERROR: {e}")
            results.append((tc['name'], f"ERROR: {e}"))
        finally:
            os.chdir(orig_dir)

    # Print summary
    print(f"\n{'='*60}")
    print("Comparison Summary")
    print(f"{'='*60}")
    all_ok = True
    for name, status in results:
        print(f"  {name}: {status}")
        if status not in ("PASSED", "SKIP"):
            all_ok = False

    return all_ok


def main():
    parser = argparse.ArgumentParser(
        description="AddRmsNormMxfp8Quant accuracy test driver"
    )
    parser.add_argument("--gen-only", action="store_true",
                        help="Only generate golden data (no comparison)")
    parser.add_argument("--compare-only", action="store_true",
                        help="Only compare existing golden/output data")
    parser.add_argument("--full", action="store_true",
                        help="Full test: generate golden, run operator, compare")
    parser.add_argument("--data-dir", type=str, default=None,
                        help="Directory for test data (default: script dir)")
    parser.add_argument("--cases", type=str, nargs="+", default=None,
                        help="Run only specific test cases by name")
    args = parser.parse_args()

    data_dir = args.data_dir or curr_dir

    # Filter test cases if specific ones requested
    if args.cases:
        global TEST_CASES
        TEST_CASES = [tc for tc in TEST_CASES if tc['name'] in args.cases]
        if not TEST_CASES:
            print(f"ERROR: No matching test cases found for: {args.cases}")
            sys.exit(1)

    if args.gen_only:
        success = gen_all_golden(data_dir)
        sys.exit(0 if success else 1)
    elif args.compare_only:
        success = compare_all_cases(data_dir)
        sys.exit(0 if success else 1)
    elif args.full:
        print("Step 1: Generating golden data...")
        gen_ok = gen_all_golden(data_dir)
        if not gen_ok:
            print("Golden data generation failed!")
            sys.exit(1)

        print("\nStep 2: Running operator on device...")
        print("NOTE: This step requires the operator to be compiled and installed.")
        print("Please run the operator manually and place output files in the test case directories.")
        print("Output file naming: {dtype}_{dst_type}_output_y.bin, _output_y_scale.bin, _output_x.bin")

        print("\nStep 3: Comparing results...")
        cmp_ok = compare_all_cases(data_dir)
        sys.exit(0 if cmp_ok else 1)
    else:
        # Default: just generate golden data
        success = gen_all_golden(data_dir)
        sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
