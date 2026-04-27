#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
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

def leaky_relu_grad_golden(gradients, features, negative_slope=0.01):
    """
    leaky_relu_grad: 
    if features > 0: backprops = gradients
    else: backprops = gradients * negative_slope
    """
    mask = features > 0
    backprops = torch.where(mask, gradients, gradients * negative_slope)
    return backprops

def gen_data_and_golden(gradients_shape_str, features_shape_str, d_type="float32", negative_slope=0.01):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.float16
    }
    np_type = d_type_dict[d_type]
    gradients_shape, _ = parse_str_to_shape_list(gradients_shape_str)
    features_shape, _ = parse_str_to_shape_list(features_shape_str)
    
    size = np.prod(gradients_shape)
    gradients_input = np.random.uniform(-2, 2, size).reshape(gradients_shape).astype(np_type)
    features_input = np.random.uniform(-3, 3, size).reshape(features_shape).astype(np_type)
    
    y_golden = leaky_relu_grad_golden(
        torch.from_numpy(gradients_input.astype(np.float32)),
        torch.from_numpy(features_input.astype(np.float32)),
        negative_slope
    ).numpy()
    tmp_golden = y_golden.astype(np_type)
    
    gradients_input.astype(np_type).tofile(f"{d_type}_gradients_input.bin")
    features_input.astype(np_type).tofile(f"{d_type}_features_input.bin")
    tmp_golden.astype(np_type).tofile(f"{d_type}_golden.bin")

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Param num must be at least 4, actually is ", len(sys.argv))
        exit(1)
    
    negative_slope = 0.01
    if len(sys.argv) >= 5:
        negative_slope = float(sys.argv[4])
    
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3], negative_slope)