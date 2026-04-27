#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import sys
import os
import numpy as np
import functools


def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip('(').strip(')')
    shape_list = [int(x) for x in shape_str.split(",")]
    return np.array(shape_list), shape_list


def fast_gelu_golden(x):
    attr = 1.702
    const_1_value = 1
    calc_dtype = x.dtype
    attr_opp = 0 - attr
    
    const_0 = np.array(attr_opp, calc_dtype)
    const_1 = np.array(const_1_value, calc_dtype)
    denominator = np.multiply(x, const_0)
    denominator = np.exp(denominator)
    denominator = np.add(denominator, const_1)
    
    denominator = np.reciprocal(denominator)
    result = np.multiply(x, denominator)
    return result


def gen_data_and_golden(input_shape_str, output_shape_str, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.float16
    }
    np_type = d_type_dict[d_type]
    input_shape, _ = parse_str_to_shape_list(input_shape_str)
    output_shape, _ = parse_str_to_shape_list(output_shape_str)
    
    size = np.prod(input_shape)
    x_input = np.random.uniform(-3, 3, size).reshape(input_shape).astype(np_type)
    
    fuseshape = [1]
    fuseshape[0] = functools.reduce(lambda a, b: a * b, x_input.shape)
    x_flat = np.reshape(x_input.astype(np.float32), fuseshape)
    
    y_golden = fast_gelu_golden(x_flat)
    tmp_golden = y_golden.astype(np_type).reshape(input_shape)
    
    x_input.astype(np_type).tofile(f"{d_type}_input.bin")
    tmp_golden.astype(np_type).tofile(f"{d_type}_golden.bin")

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Param num must be 4, actually is ", len(sys.argv))
        exit(1)
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3])