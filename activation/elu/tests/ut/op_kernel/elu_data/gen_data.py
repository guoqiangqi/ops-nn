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

def elu_golden(x, alpha=1.0, scale=1.0, input_scale=1.0):
    """
    elu: f(x) = alpha * (exp(scale * input_scale * x) - 1) if x <= 0
                scale * input_scale * x if x > 0
    PyTorch elu: alpha * (exp(x) - 1) if x <= 0, x if x > 0
    """
    scaled_x = scale * input_scale * x
    result = torch.nn.functional.elu(scaled_x, alpha=alpha)
    return result

def gen_data_and_golden(input_shape_str, output_shape_str, d_type="float32", alpha=1.0, scale=1.0, input_scale=1.0):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.float16
    }
    np_type = d_type_dict[d_type]
    input_shape, _ = parse_str_to_shape_list(input_shape_str)
    output_shape, _ = parse_str_to_shape_list(output_shape_str)
    
    size = np.prod(input_shape)
    x_input = np.random.uniform(-3, 3, size).reshape(input_shape).astype(np_type)
    
    y_golden = elu_golden(torch.from_numpy(x_input.astype(np.float32)), alpha, scale, input_scale).numpy()
    tmp_golden = y_golden.astype(np_type)
    
    x_input.astype(np_type).tofile(f"{d_type}_input.bin")
    tmp_golden.astype(np_type).tofile(f"{d_type}_golden.bin")

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Param num must be at least 4, actually is ", len(sys.argv))
        exit(1)
    
    alpha = 1.0
    if len(sys.argv) >= 5:
        alpha = float(sys.argv[4])
    
    scale = 1.0
    input_scale = 1.0
    
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3], alpha, scale, input_scale)