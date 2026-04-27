#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.

import sys
import os
import numpy as np

def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip('(').strip(')')
    shape_list = [int(x) for x in shape_str.split(",")]
    return np.array(shape_list), shape_list

def swish_golden(x, scale=1.0):
    """
    swish: y = x * sigmoid(scale * x)
    """
    sigmoid_x = 1.0 / (1.0 + np.exp(-scale * x))
    return x * sigmoid_x

def gen_data_and_golden(input_shape_str, output_shape_str, d_type="float32", scale=1.0):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.float16
    }
    np_type = d_type_dict[d_type]
    input_shape, _ = parse_str_to_shape_list(input_shape_str)
    
    size = np.prod(input_shape)
    x_input = np.random.uniform(-5, 5, size).reshape(input_shape).astype(np_type)
    
    y_golden = swish_golden(x_input.astype(np.float32), scale).astype(np_type)
    
    x_input.astype(np_type).tofile(f"{d_type}_input.bin")
    y_golden.astype(np_type).tofile(f"{d_type}_golden.bin")

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Param num must be at least 4, actually is ", len(sys.argv))
        exit(1)
    
    scale = 1.0
    if len(sys.argv) >= 5:
        scale = float(sys.argv[4])
    
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3], scale)