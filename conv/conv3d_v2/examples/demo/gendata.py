#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import numpy as np
import os
import torch
import csv
import ast
import sys
import tensorflow as tf
dtype_map = {
    "float": np.float32,
    "float16": np.float16,
    "bfloat16": tf.bfloat16.as_numpy_dtype,
}

def load_case_by_index(csv_path, line_idx):
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=1):
            if idx == line_idx:
                in_dtype = row["in_dtype"]
                input_shape = tuple(ast.literal_eval(row["fmap_shape"]))
                weight_shape = tuple(ast.literal_eval(row["weight_shape"]))
                stride = tuple(ast.literal_eval(row["strides"]))
                dilation = tuple(ast.literal_eval(row["dilations"]))
                groups = int(row["groups"])
                pads = ast.literal_eval(row["pads"])
                padding = (pads[0], pads[2], pads[4])
                bias_shape = None
                if int(row["bias"]) == 1:
                    bias_shape = (weight_shape[0],)
                np_dtype = dtype_map.get(in_dtype.lower(), np.float32)

                input_np = np.random.uniform(-1, 1, input_shape)
                input_np = input_np.astype(np_dtype)
                input_np.tofile('input/fmap_gm.bin')
                input_np = input_np.astype(np.float32)

                weight_np = np.random.uniform(-1, 1, weight_shape)
                weight_np = weight_np.astype(np_dtype)
                weight_np.tofile('input/weight_gm.bin')
                weight_np = weight_np.astype(np.float32)

                if bias_shape is not None:
                    bias_np = np.random.uniform(-1, 1, bias_shape)
                    bias_np = bias_np.astype(np_dtype) 
                    bias_np.tofile('input/bias_gm.bin')
                bias_np = bias_np.astype(np.float32) if bias_shape is not None else None
                return (
                    in_dtype,
                    input_shape,
                    weight_shape,
                    bias_shape,
                    dilation,
                    stride,
                    padding,
                    groups,
                    input_np,
                    weight_np,
                    bias_np,
                )
    raise ValueError(f"line {line_idx} not found in {csv_path}")

def torch_cpu(input_np, weight_np, bias_np, stride, padding, dilation, groups):
    input_x = torch.tensor(input_np, dtype=torch.float32)
    weight = torch.tensor(weight_np, dtype=torch.float32)
    bias = torch.tensor(bias_np, dtype=torch.float32) if bias_np is not None else None
    input_x.requires_grad = False
    weight.requires_grad = False
    if bias is not None:
        bias.requires_grad = False
    out = torch.nn.functional.conv3d(input_x, weight, bias, stride, padding, dilation, groups)
    return out.cpu().numpy()

if __name__ == "__main__":
    os.system("mkdir -p input")
    os.system("mkdir -p output")
    if len(sys.argv) != 3:
        sys.exit(1)
    csv_path = sys.argv[1]
    line_idx = int(sys.argv[2])
    (   
        in_dtype,
        input_shape,
        weight_shape,
        bias_shape,
        dilation,
        stride,
        padding,
        groups,
        input_np,
        weight_np,
        bias_np,
    ) = load_case_by_index(csv_path, line_idx)
    out_cmp = torch_cpu(input_np, weight_np, bias_np, stride, padding, dilation, groups)
    np_dtype = dtype_map.get(in_dtype.lower(), np.float32)
    out_cmp.astype(np_dtype).tofile('output/golden.bin')