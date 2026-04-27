#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import sys
import numpy as np
import torch

def gen_golden_data_simple(shape_str, weight_shape_str, dtype):
    dtype_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.bfloat16,
    }
    np_dtype = dtype_dict[dtype]
    
    shape_list = [int(x) for x in shape_str.strip('(').strip(')').split(",")]
    shape = tuple(shape_list)
    
    weight_shape_list = [int(x) for x in weight_shape_str.strip('(').strip(')').split(",")]
    weight_shape = tuple(weight_shape_list)
    
    data_gradients = np.random.uniform(-2, 2, shape).astype(np_dtype)
    data_features = np.random.uniform(-2, 2, shape).astype(np_dtype)
    data_weights = np.random.uniform(-1, 1, weight_shape).astype(np_dtype)
    
    x_dtype = data_features.dtype
    if x_dtype.name in ["bfloat16", "float16"]:
        data_features = data_features.astype(np.float32)
        data_gradients = data_gradients.astype(np.float32)
        data_weights = data_weights.astype(np.float32)
    
    gradients_torch = torch.from_numpy(data_gradients.copy())
    features_torch = torch.from_numpy(data_features.copy())
    weights_torch = torch.from_numpy(data_weights.copy())
    
    golden_dx = torch.zeros_like(features_torch)
    golden_da = torch.zeros_like(features_torch)
    
    for i in range(features_torch.shape[0]):
        for j in range(features_torch.shape[1]):
            weight_val = weights_torch[0] if weight_shape[0] == 1 else weights_torch[j]
            mask = features_torch[i, j] > 0
            golden_dx[i, j] = torch.where(mask, gradients_torch[i, j], weight_val * gradients_torch[i, j])
            golden_da[i, j] = torch.where(mask, torch.zeros_like(features_torch[i, j]), features_torch[i, j] * gradients_torch[i, j])
    
    golden_dx = golden_dx.numpy()
    golden_da = golden_da.numpy()
    
    if x_dtype.name in ["bfloat16", "float16"]:
        golden_dx = golden_dx.astype(x_dtype, copy=False)
        golden_da = golden_da.astype(x_dtype, copy=False)
    
    data_gradients.tofile("./input_gradients.bin")
    data_features.tofile("./input_features.bin")
    data_weights.tofile("./input_weights.bin")
    golden_dx.tofile("./golden_dx.bin")
    golden_da.tofile("./golden_da.bin")

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python gen_data.py <shape> <weight_shape> <dtype>")
        print("Example: python gen_data.py '(2,4,8,8)' '(4)' float32")
        print("Example: python gen_data.py '(2,4,8,8)' '(1)' float32 (scalar weight)")
        exit(1)
    gen_golden_data_simple(sys.argv[1], sys.argv[2], sys.argv[3])