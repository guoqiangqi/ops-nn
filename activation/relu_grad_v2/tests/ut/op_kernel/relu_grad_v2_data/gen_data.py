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


def relu_grad_v2_golden(gradients, mask):
    """
    relu_grad_v2: 
    if mask > 0: backprops = gradients
    else: backprops = 0
    """
    mask_bool = mask > 0
    backprops = np.where(mask_bool, gradients, 0)
    return backprops


def gen_data_and_golden(gradients_shape_str, mask_shape_str, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.float16,
        "int32": np.int32,
        "int8": np.int8,
        "uint8": np.uint8
    }
    np_type = d_type_dict[d_type]
    gradients_shape, _ = parse_str_to_shape_list(gradients_shape_str)
    mask_shape, _ = parse_str_to_shape_list(mask_shape_str)
    
    size = np.prod(gradients_shape)
    if d_type in ["int32", "int8"]:
        gradients_input = np.random.randint(-10, 10, size).reshape(gradients_shape).astype(np_type)
        mask_input = np.random.randint(0, 2, size).reshape(mask_shape).astype(np.uint8)
    elif d_type == "uint8":
        gradients_input = np.random.randint(0, 20, size).reshape(gradients_shape).astype(np_type)
        mask_input = np.random.randint(0, 2, size).reshape(mask_shape).astype(np.uint8)
    else:
        gradients_input = np.random.uniform(-2, 2, size).reshape(gradients_shape).astype(np_type)
        mask_input = np.random.randint(0, 2, size).reshape(mask_shape).astype(np.uint8)
    
    y_golden = relu_grad_v2_golden(gradients_input.astype(np.float32), mask_input.astype(np.float32)).astype(np_type)
    
    gradients_input.astype(np_type).tofile(f"{d_type}_gradients_input.bin")
    mask_input.astype(np.uint8).tofile(f"{d_type}_mask_input.bin")
    y_golden.astype(np_type).tofile(f"{d_type}_golden.bin")

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Param num must be at least 4, actually is ", len(sys.argv))
        exit(1)
    
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3])