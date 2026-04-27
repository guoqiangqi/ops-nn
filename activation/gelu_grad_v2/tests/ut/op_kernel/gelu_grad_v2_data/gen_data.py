#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import sys
import numpy as np
import torch
import torch.nn.functional as F

def gen_golden_data_simple(shape_str, dtype, approximate):
    dtype_dict = {
        "float32": np.float32,
        "float16": np.float16,
    }
    np_dtype = dtype_dict[dtype]
    
    shape_list = [int(x) for x in shape_str.strip('(').strip(')').split(",")]
    shape = tuple(shape_list)
    
    data_dy = np.random.uniform(-2, 2, shape).astype(np_dtype)
    data_x = np.random.uniform(-2, 2, shape).astype(np_dtype)
    
    tensor_dy = torch.tensor(data_dy.astype(np.float32), dtype=torch.float32)
    tensor_x = torch.tensor(data_x.astype(np.float32), dtype=torch.float32)
    
    if approximate == "none":
        cdf = 0.5 * (1.0 + torch.erf(tensor_x / torch.sqrt(torch.tensor(2.0))))
        pdf = torch.exp(-0.5 * tensor_x * tensor_x) / torch.sqrt(torch.tensor(2.0 * np.pi))
        golden = tensor_dy * (cdf + tensor_x * pdf)
    else:
        kBeta = 0.7978845608028654
        kKappa = 0.044715
        x_cubed = tensor_x * tensor_x * tensor_x
        inner = kBeta * (tensor_x + kKappa * x_cubed)
        tanh_inner = torch.tanh(inner)
        derivative = 0.5 * (1.0 + tanh_inner) + 0.5 * tensor_x * (1.0 - tanh_inner * tanh_inner) * (kBeta + 3.0 * kKappa * tensor_x * tensor_x)
        golden = tensor_dy * derivative
    tmp_golden = np.array(golden).astype(np_dtype)
    
    data_dy.tofile("./input_dy.bin")
    data_x.tofile("./input_x.bin")
    tmp_golden.tofile("./golden.bin")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python gen_data.py <shape> <dtype> <approximate>")
        print("Example: python gen_data.py '(128, 64)' float32 none")
        exit(1)
    gen_golden_data_simple(sys.argv[1], sys.argv[2], sys.argv[3])