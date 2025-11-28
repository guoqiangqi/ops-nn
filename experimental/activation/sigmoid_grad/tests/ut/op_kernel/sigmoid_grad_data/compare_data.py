#!/usr/bin/env python3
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

import sys
import os
import numpy as np
import re


def compare_data(d_type="float32"):
    golden_file = f"{d_type}_golden_t_sigmoid_grad.bin"
    output_file = f"{d_type}_output_t_sigmoid_grad.bin"
    
    # Read golden data
    golden_data = np.fromfile(golden_file, dtype=np.float32)
    
    # Read output data
    output_data = np.fromfile(output_file, dtype=np.float32)
    
    # Check if sizes match
    if golden_data.shape != output_data.shape:
        print(f"Error: Shape mismatch! Golden: {golden_data.shape}, Output: {output_data.shape}")
        return False
    
    # Calculate absolute and relative errors
    abs_error = np.abs(golden_data - output_data)
    rel_error = np.abs((golden_data - output_data) / (golden_data + 1e-8))
    
    # Set tolerance based on data type
    if d_type == "float16":
        abs_tol = 1e-3
        rel_tol = 1e-2
    else:  # float32
        abs_tol = 1e-6
        rel_tol = 1e-5
    
    # Check for errors
    max_abs_error = np.max(abs_error)
    max_rel_error = np.max(rel_error)
    
    print(f"Data type: {d_type}")
    print(f"Max absolute error: {max_abs_error}")
    print(f"Max relative error: {max_rel_error}")
    
    # Check if all errors are within tolerance
    abs_pass = np.all(abs_error <= abs_tol)
    rel_pass = np.all(rel_error <= rel_tol)
    
    if abs_pass and rel_pass:
        print("Test PASSED! All values are within tolerance.")
        return True
    else:
        print("Test FAILED! Some values exceed tolerance.")
        print(f"Absolute tolerance: {abs_tol}")
        print(f"Relative tolerance: {rel_tol}")
        
        # Find indices where errors exceed tolerance
        abs_fail_indices = np.where(abs_error > abs_tol)[0]
        rel_fail_indices = np.where(rel_error > rel_tol)[0]
        
        if len(abs_fail_indices) > 0:
            print(f"Absolute error failures at indices: {abs_fail_indices[:10]}")  # Show first 10
        if len(rel_fail_indices) > 0:
            print(f"Relative error failures at indices: {rel_fail_indices[:10]}")  # Show first 10
        
        return False


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python3 compare_data.py <d_type>")
        print("Example: python3 compare_data.py float16")
        exit(1)
    
    d_type = sys.argv[1]
    success = compare_data(d_type)
    
    if not success:
        exit(1)
    else:
        exit(0)