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
import functools
import argparse


def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip('(').strip(')')
    shape_list = [int(x) for x in shape_str.split(",")]
    return np.array(shape_list), shape_list


def elu_golden(x, alpha=1.0, scale=1.0, input_scale=1.0):
    calc_dtype = x.dtype
    x_scaled = x * input_scale
    
    result = np.where(
        x_scaled > 0,
        x_scaled * scale,
        alpha * (np.exp(x_scaled) - 1) * scale
    )
    return result


def gen_data_and_golden(input_shape_str, output_shape_str, d_type="float32", alpha=1.0, scale=1.0, input_scale=1.0):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.float16
    }
    np_type = d_type_dict[d_type]
    input_shape, _ = parse_str_to_shape_list(input_shape_str)
    output_shape, _ = parse_str_to_shape_list(output_shape_str)
    
    size = np.prod(input_shape)
    x_input = np.random.uniform(-5, 5, size).reshape(input_shape).astype(np_type)
    
    fuseshape = [1]
    fuseshape[0] = functools.reduce(lambda a, b: a * b, x_input.shape)
    x_flat = np.reshape(x_input.astype(np.float32), fuseshape)
    
    y_golden = elu_golden(x_flat, alpha, scale, input_scale)
    tmp_golden = y_golden.astype(np_type).reshape(input_shape)
    
    x_input.astype(np_type).tofile(f"{d_type}_input.bin")
    tmp_golden.astype(np_type).tofile(f"{d_type}_golden.bin")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate ELU test data')
    parser.add_argument('input_shape', type=str, help='Input shape string, e.g., "(2, 4)"')
    parser.add_argument('output_shape', type=str, help='Output shape string, e.g., "(2, 4)"')
    parser.add_argument('dtype', type=str, help='Data type, e.g., "float32"')
    parser.add_argument('--alpha', type=float, default=1.0, help='Alpha parameter for ELU')
    parser.add_argument('--scale', type=float, default=1.0, help='Scale parameter for ELU')
    parser.add_argument('--input_scale', type=float, default=1.0, help='Input scale parameter for ELU')
    
    args = parser.parse_args()
    
    os.system("rm -rf *.bin")
    gen_data_and_golden(args.input_shape, args.output_shape, args.dtype, args.alpha, args.scale, args.input_scale)