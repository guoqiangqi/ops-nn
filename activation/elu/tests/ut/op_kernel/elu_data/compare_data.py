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
import argparse


def elu_golden(x, alpha=1.0, scale=1.0, input_scale=1.0):
    calc_dtype = x.dtype
    x_scaled = x * input_scale
    
    result = np.where(
        x_scaled > 0,
        x_scaled * scale,
        alpha * (np.exp(x_scaled) - 1) * scale
    )
    return result


def compare_data(d_type="float32", alpha=1.0, scale=1.0, input_scale=1.0):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.float16
    }
    np_type = d_type_dict[d_type]
    
    golden_file = f"{d_type}_golden.bin"
    output_file = f"{d_type}_output.bin"
    input_file = f"{d_type}_input.bin"
    
    if not os.path.exists(golden_file):
        print(f"Golden file {golden_file} not found")
        return False
    
    if not os.path.exists(output_file):
        print(f"Output file {output_file} not found")
        return False
    
    golden_data = np.fromfile(golden_file, dtype=np_type)
    output_data = np.fromfile(output_file, dtype=np_type)
    
    golden_data_float = golden_data.astype(np.float32)
    output_data_float = output_data.astype(np.float32)
    
    diff = np.abs(golden_data_float - output_data_float)
    max_diff = np.max(diff)
    mean_diff = np.mean(diff)
    
    threshold_dict = {
        "float32": 1e-5,
        "float16": 1e-2,
        "bfloat16": 1e-2
    }
    threshold = threshold_dict[d_type]
    
    print(f"Max difference: {max_diff}")
    print(f"Mean difference: {mean_diff}")
    
    if max_diff < threshold:
        print(f"Comparison passed! Max diff {max_diff} < threshold {threshold}")
        return True
    else:
        print(f"Comparison failed! Max diff {max_diff} >= threshold {threshold}")
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Compare ELU output data')
    parser.add_argument('dtype', type=str, help='Data type, e.g., "float32"')
    parser.add_argument('--alpha', type=float, default=1.0, help='Alpha parameter for ELU')
    parser.add_argument('--scale', type=float, default=1.0, help='Scale parameter for ELU')
    parser.add_argument('--input_scale', type=float, default=1.0, help='Input scale parameter for ELU')
    
    args = parser.parse_args()
    
    result = compare_data(args.dtype, args.alpha, args.scale, args.input_scale)
    if result:
        sys.exit(0)
    else:
        sys.exit(1)