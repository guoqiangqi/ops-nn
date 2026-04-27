#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import sys
import os
import numpy as np
import torch

def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip('(').strip(')')
    shape_list = [int(x) for x in shape_str.split(",")]
    return np.array(shape_list), shape_list

def elu_grad_v2_golden(grads, activations, alpha=1.0, scale=1.0, input_scale=1.0, is_result=False):
    grads_tensor = torch.from_numpy(grads.astype(np.float32))
    activations_tensor = torch.from_numpy(activations.astype(np.float32))
    
    activations_requiring_grad = torch.from_numpy(activations.astype(np.float32))
    activations_requiring_grad.requires_grad = True
    
    elu_out = torch.nn.functional.elu(activations_requiring_grad, alpha=alpha)
    elu_out.backward(grads_tensor)
    
    return activations_requiring_grad.grad.numpy()

def gen_data_and_golden(grads_shape_str, activations_shape_str, d_type="float32", alpha=1.0, scale=1.0, input_scale=1.0, is_result=False):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.float16
    }
    np_type = d_type_dict[d_type]
    grads_shape, _ = parse_str_to_shape_list(grads_shape_str)
    activations_shape, _ = parse_str_to_shape_list(activations_shape_str)
    
    size = np.prod(grads_shape)
    grads_input = np.random.uniform(-2, 2, size).reshape(grads_shape).astype(np_type)
    activations_input = np.random.uniform(-3, 3, size).reshape(activations_shape).astype(np_type)
    
    y_golden = elu_grad_v2_golden(grads_input, activations_input, alpha, scale, input_scale, is_result)
    tmp_golden = y_golden.astype(np_type)
    
    grads_input.astype(np_type).tofile(f"{d_type}_grads_input.bin")
    activations_input.astype(np_type).tofile(f"{d_type}_activations_input.bin")
    tmp_golden.astype(np_type).tofile(f"{d_type}_golden.bin")

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Param num must be at least 4, actually is ", len(sys.argv))
        exit(1)
    
    alpha = 1.0
    scale = 1.0
    input_scale = 1.0
    is_result = False
    
    if len(sys.argv) >= 5:
        alpha = float(sys.argv[4])
    if len(sys.argv) >= 6:
        scale = float(sys.argv[5])
    if len(sys.argv) >= 7:
        input_scale = float(sys.argv[6])
    if len(sys.argv) >= 8:
        is_result = sys.argv[7].lower() == 'true'
    
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3], alpha, scale, input_scale, is_result)