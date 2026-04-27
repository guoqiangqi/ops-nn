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


def log_softmax_grad_golden(grad, output, axis=-1):
    """
    log_softmax_grad: grad - output * exp(output) * sum(grad)
    """
    softmax_output = torch.exp(output)
    sum_grad = torch.sum(grad, dim=axis, keepdim=True)
    y = grad - softmax_output * sum_grad
    return y


def gen_data_and_golden(grad_shape_str, output_shape_str, d_type="float32", axis=-1):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.float16
    }
    np_type = d_type_dict[d_type]
    grad_shape, _ = parse_str_to_shape_list(grad_shape_str)
    output_shape, _ = parse_str_to_shape_list(output_shape_str)
    
    size = np.prod(grad_shape)
    grad_input = np.random.uniform(-1, 1, size).reshape(grad_shape).astype(np_type)
    output_input = np.random.uniform(-5, 0, size).reshape(output_shape).astype(np_type)
    
    y_golden = log_softmax_grad_golden(
        torch.from_numpy(grad_input.astype(np.float32)),
        torch.from_numpy(output_input.astype(np.float32)),
        axis
    ).numpy()
    tmp_golden = y_golden.astype(np_type)
    
    grad_input.astype(np_type).tofile(f"{d_type}_grad_input.bin")
    output_input.astype(np_type).tofile(f"{d_type}_output_input.bin")
    tmp_golden.astype(np_type).tofile(f"{d_type}_golden.bin")

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Param num must be at least 4, actually is ", len(sys.argv))
        exit(1)
    
    axis = -1
    if len(sys.argv) >= 5:
        axis = int(sys.argv[4])
    
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3], axis)