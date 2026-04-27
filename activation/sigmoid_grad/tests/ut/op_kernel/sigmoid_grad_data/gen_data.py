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

def sigmoid_grad_golden(y, dy):
    """
    sigmoid_grad: z = y * (1 - y) * dy
    """
    return y * (1 - y) * dy

def gen_data_and_golden(y_shape_str, dy_shape_str, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.float16
    }
    np_type = d_type_dict[d_type]
    y_shape, _ = parse_str_to_shape_list(y_shape_str)
    dy_shape, _ = parse_str_to_shape_list(dy_shape_str)
    
    size = np.prod(y_shape)
    y_input = np.random.uniform(0, 1, size).reshape(y_shape).astype(np_type)
    dy_input = np.random.uniform(-2, 2, size).reshape(dy_shape).astype(np_type)
    
    z_golden = sigmoid_grad_golden(y_input.astype(np.float32), dy_input.astype(np.float32)).astype(np_type)
    
    y_input.astype(np_type).tofile(f"{d_type}_y_input.bin")
    dy_input.astype(np_type).tofile(f"{d_type}_dy_input.bin")
    z_golden.astype(np_type).tofile(f"{d_type}_golden.bin")

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Param num must be at least 4, actually is ", len(sys.argv))
        exit(1)
    
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3])