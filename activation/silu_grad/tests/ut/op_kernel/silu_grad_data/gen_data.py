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

def silu_grad_golden(dy, x):
    """
    silu_grad: dx = dy * (sigmoid(x) + x * sigmoid(x) * (1 - sigmoid(x)))
    dx = dy * sigmoid(x) * (1 + x * (1 - sigmoid(x)))
    """
    sigmoid_x = 1.0 / (1.0 + np.exp(-x))
    return dy * sigmoid_x * (1 + x * (1 - sigmoid_x))

def gen_data_and_golden(dy_shape_str, x_shape_str, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.float16
    }
    np_type = d_type_dict[d_type]
    dy_shape, _ = parse_str_to_shape_list(dy_shape_str)
    x_shape, _ = parse_str_to_shape_list(x_shape_str)
    
    size = np.prod(dy_shape)
    dy_input = np.random.uniform(-2, 2, size).reshape(dy_shape).astype(np_type)
    x_input = np.random.uniform(-5, 5, size).reshape(x_shape).astype(np_type)
    
    dx_golden = silu_grad_golden(dy_input.astype(np.float32), x_input.astype(np.float32)).astype(np_type)
    
    dy_input.astype(np_type).tofile(f"{d_type}_dy_input.bin")
    x_input.astype(np_type).tofile(f"{d_type}_x_input.bin")
    dx_golden.astype(np_type).tofile(f"{d_type}_golden.bin")

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Param num must be at least 4, actually is ", len(sys.argv))
        exit(1)
    
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3])