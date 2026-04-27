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

def relu_v2_golden(x):
    """
    relu_v2: y = max(0, x)
    """
    return np.maximum(0, x)

def gen_data_and_golden(input_shape_str, output_shape_str, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.float16,
        "int32": np.int32,
        "int8": np.int8,
        "uint8": np.uint8
    }
    np_type = d_type_dict[d_type]
    input_shape, _ = parse_str_to_shape_list(input_shape_str)
    
    size = np.prod(input_shape)
    if d_type in ["int32", "int8"]:
        x_input = np.random.randint(-10, 10, size).reshape(input_shape).astype(np_type)
    elif d_type == "uint8":
        x_input = np.random.randint(0, 20, size).reshape(input_shape).astype(np_type)
    else:
        x_input = np.random.uniform(-5, 5, size).reshape(input_shape).astype(np_type)
    
    y_golden = relu_v2_golden(x_input.astype(np.float32)).astype(np_type)
    
    x_input.astype(np_type).tofile(f"{d_type}_input.bin")
    y_golden.astype(np_type).tofile(f"{d_type}_golden.bin")

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Param num must be at least 4, actually is ", len(sys.argv))
        exit(1)
    
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3])