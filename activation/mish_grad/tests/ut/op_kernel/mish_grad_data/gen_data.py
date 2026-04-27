#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.

import sys
import os
import numpy as np
import torch

def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip('(').strip(')')
    shape_list = [int(x) for x in shape_str.split(",")]
    return np.array(shape_list), shape_list

def mish_grad_golden(grad, x):
    """
    mish_grad: 
    derivative of x * tanh(softplus(x))
    """
    sp = torch.nn.functional.softplus(x)
    tanh_sp = torch.tanh(sp)
    sp_sigmoid = torch.sigmoid(x)
    
    grad_x = grad * (tanh_sp + x * sp_sigmoid * (1 - tanh_sp ** 2))
    return grad_x

def gen_data_and_golden(grad_shape_str, x_shape_str, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.float16
    }
    np_type = d_type_dict[d_type]
    grad_shape, _ = parse_str_to_shape_list(grad_shape_str)
    x_shape, _ = parse_str_to_shape_list(x_shape_str)
    
    size = np.prod(grad_shape)
    grad_input = np.random.uniform(-1, 1, size).reshape(grad_shape).astype(np_type)
    x_input = np.random.uniform(-5, 5, size).reshape(x_shape).astype(np_type)
    
    y_golden = mish_grad_golden(
        torch.from_numpy(grad_input.astype(np.float32)),
        torch.from_numpy(x_input.astype(np.float32))
    ).numpy()
    tmp_golden = y_golden.astype(np_type)
    
    grad_input.astype(np_type).tofile(f"{d_type}_grad_input.bin")
    x_input.astype(np_type).tofile(f"{d_type}_x_input.bin")
    tmp_golden.astype(np_type).tofile(f"{d_type}_golden.bin")

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Param num must be at least 4, actually is ", len(sys.argv))
        exit(1)
    
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3])