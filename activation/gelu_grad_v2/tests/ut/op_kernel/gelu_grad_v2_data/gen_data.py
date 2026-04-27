#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file in compliance with the License.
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

def gelu_grad_v2_golden(dy, x, approximate="none"):
    x_tensor = torch.from_numpy(x.astype(np.float32))
    dy_tensor = torch.from_numpy(dy.astype(np.float32))
    
    x_requiring_grad = torch.from_numpy(x.astype(np.float32))
    x_requiring_grad.requires_grad = True
    gelu_out = torch.nn.functional.gelu(x_requiring_grad, approximate=approximate)
    gelu_out.backward(dy_tensor)
    
    return x_requiring_grad.grad.numpy()

def gen_data_and_golden(dy_shape_str, x_shape_str, d_type="float32", approximate="none"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.float16
    }
    np_type = d_type_dict[d_type]
    dy_shape, _ = parse_str_to_shape_list(dy_shape_str)
    x_shape, _ = parse_str_to_shape_list(x_shape_str)
    
    size = np.prod(dy_shape)
    dy_input = np.random.uniform(-1, 1, size).reshape(dy_shape).astype(np_type)
    x_input = np.random.uniform(-3, 3, size).reshape(x_shape).astype(np_type)
    
    y_golden = gelu_grad_v2_golden(dy_input, x_input, approximate)
    tmp_golden = y_golden.astype(np_type)
    
    dy_input.astype(np_type).tofile(f"{d_type}_dy_input.bin")
    x_input.astype(np_type).tofile(f"{d_type}_x_input.bin")
    tmp_golden.astype(np_type).tofile(f"{d_type}_golden.bin")

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Param num must be at least 4, actually is ", len(sys.argv))
        exit(1)
    
    approximate = "none"
    if len(sys.argv) >= 5:
        approximate = sys.argv[4]
    
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3], approximate)