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

def logsigmoid_grad_golden(grads, features):
    """
    logsigmoid_grad: d(logsigmoid(x))/dx = sigmoid(x) * (1 - sigmoid(x)) / sigmoid(x) = sigmoid(x) - but simpler:
    if x < 0: grad = 1 / (1 + exp(-|x|)) = 1 / (1 + exp(x))
    else: grad = exp(-|x|) / (1 + exp(-|x|)) = exp(-x) / (1 + exp(-x))
    """
    abs_x = torch.abs(features)
    neg_abs_x = -abs_x
    exp_neg_abs = torch.exp(neg_abs_x)
    exp_neg_abs_add = exp_neg_abs + 1.0
    
    select = torch.where(features < 0, torch.ones_like(features), exp_neg_abs)
    answer = select / exp_neg_abs_add
    return grads * answer

def gen_data_and_golden(grads_shape_str, features_shape_str, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.float16
    }
    np_type = d_type_dict[d_type]
    grads_shape, _ = parse_str_to_shape_list(grads_shape_str)
    features_shape, _ = parse_str_to_shape_list(features_shape_str)
    
    size = np.prod(grads_shape)
    grads_input = np.random.uniform(-2, 2, size).reshape(grads_shape).astype(np_type)
    features_input = np.random.uniform(-5, 5, size).reshape(features_shape).astype(np_type)
    
    grads_tensor = torch.from_numpy(grads_input.astype(np.float32))
    features_tensor = torch.from_numpy(features_input.astype(np.float32))
    
    y_golden = logsigmoid_grad_golden(grads_tensor, features_tensor).numpy()
    tmp_golden = y_golden.astype(np_type)
    
    grads_input.astype(np_type).tofile(f"{d_type}_grads_input.bin")
    features_input.astype(np_type).tofile(f"{d_type}_features_input.bin")
    tmp_golden.astype(np_type).tofile(f"{d_type}_golden.bin")

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Param num must be at least 4, actually is ", len(sys.argv))
        exit(1)
    
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3])