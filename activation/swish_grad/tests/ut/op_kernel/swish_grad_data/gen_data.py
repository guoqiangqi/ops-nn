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

def swish_grad_golden(grad, x, scale=1.0):
    """
    swish_grad: grad_x = grad * (sigmoid(scale*x) + scale*x*sigmoid(scale*x)*(1-sigmoid(scale*x)))
    """
    sigmoid_x = 1.0 / (1.0 + np.exp(-scale * x))
    return grad * sigmoid_x * (1 + scale * x * (1 - sigmoid_x))

def gen_data_and_golden(grad_shape_str, x_shape_str, d_type="float32", scale=1.0):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.float16
    }
    np_type = d_type_dict[d_type]
    grad_shape, _ = parse_str_to_shape_list(grad_shape_str)
    x_shape, _ = parse_str_to_shape_list(x_shape_str)
    
    size = np.prod(grad_shape)
    grad_input = np.random.uniform(-2, 2, size).reshape(grad_shape).astype(np_type)
    x_input = np.random.uniform(-5, 5, size).reshape(x_shape).astype(np_type)
    
    grad_x_golden = swish_grad_golden(grad_input.astype(np.float32), x_input.astype(np.float32), scale).astype(np_type)
    
    grad_input.astype(np_type).tofile(f"{d_type}_grad_input.bin")
    x_input.astype(np_type).tofile(f"{d_type}_x_input.bin")
    grad_x_golden.astype(np_type).tofile(f"{d_type}_golden.bin")

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Param num must be at least 4, actually is ", len(sys.argv))
        exit(1)
    
    scale = 1.0
    if len(sys.argv) >= 5:
        scale = float(sys.argv[4])
    
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3], scale)