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

def hardtanh_grad_golden(result, grad, min_val=-1.0, max_val=1.0):
    """
    hardtanh_grad: torch.where((result <= min_val) | (result >= max_val), 0.0, grad)
    If result is in [min_val, max_val], output is grad; otherwise output is 0.
    """
    mask = (result > min_val) & (result < max_val)
    output = torch.where(mask, grad, torch.zeros_like(grad))
    return output

def gen_data_and_golden(result_shape_str, grad_shape_str, d_type="float32", min_val=-1.0, max_val=1.0):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.float16
    }
    np_type = d_type_dict[d_type]
    result_shape, _ = parse_str_to_shape_list(result_shape_str)
    grad_shape, _ = parse_str_to_shape_list(grad_shape_str)
    
    size = np.prod(result_shape)
    result_input = np.random.uniform(-3, 3, size).reshape(result_shape).astype(np_type)
    grad_input = np.random.uniform(-2, 2, size).reshape(grad_shape).astype(np_type)
    
    y_golden = hardtanh_grad_golden(
        torch.from_numpy(result_input.astype(np.float32)),
        torch.from_numpy(grad_input.astype(np.float32)),
        min_val,
        max_val
    ).numpy()
    tmp_golden = y_golden.astype(np_type)
    
    result_input.astype(np_type).tofile(f"{d_type}_result_input.bin")
    grad_input.astype(np_type).tofile(f"{d_type}_grad_input.bin")
    tmp_golden.astype(np_type).tofile(f"{d_type}_golden.bin")

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Param num must be at least 4, actually is ", len(sys.argv))
        exit(1)
    
    min_val = -1.0
    max_val = 1.0
    if len(sys.argv) >= 5:
        min_val = float(sys.argv[4])
    if len(sys.argv) >= 6:
        max_val = float(sys.argv[5])
    
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3], min_val, max_val)