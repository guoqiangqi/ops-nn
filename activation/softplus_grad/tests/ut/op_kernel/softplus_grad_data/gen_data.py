#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import sys
import numpy as np


def sigmoid_stable(x):
    """Numerically stable sigmoid matching the kernel implementation."""
    pos_mask = x >= 0
    neg_mask = ~pos_mask
    result = np.zeros_like(x, dtype=np.float64)
    # x >= 0: 1 / (1 + exp(-x))
    result[pos_mask] = 1.0 / (1.0 + np.exp(-x[pos_mask]))
    # x < 0: exp(x) / (1 + exp(x))
    exp_x = np.exp(x[neg_mask])
    result[neg_mask] = exp_x / (1.0 + exp_x)
    return result


def gen_golden_data(shape_str, dtype):
    dtype_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.float32,  # numpy doesn't have bfloat16, use float32 for storage
    }
    np_dtype = dtype_dict[dtype]

    shape_list = [int(x) for x in shape_str.strip('(').strip(')').split(",")]
    shape = tuple(shape_list)

    # Generate random gradients and features
    data_grad = np.random.uniform(-3, 3, shape).astype(np_dtype)
    data_features = np.random.uniform(-10, 10, shape).astype(np_dtype)

    # Compute golden: backprops = gradients * sigmoid(features)
    features_f64 = data_features.astype(np.float64)
    grad_f64 = data_grad.astype(np.float64)
    sig = sigmoid_stable(features_f64)
    golden = (grad_f64 * sig).astype(np_dtype)

    if dtype == "bfloat16":
        # Store as uint16 (bfloat16 binary representation)
        import struct
        grad_bytes = bytearray()
        features_bytes = bytearray()
        golden_bytes = bytearray()
        for v in data_grad.flatten():
            # Convert float32 to bfloat16 by truncating lower 16 bits
            f32_bytes = struct.pack('f', float(v))
            grad_bytes.extend(f32_bytes[2:4])  # upper 16 bits
        for v in data_features.flatten():
            f32_bytes = struct.pack('f', float(v))
            features_bytes.extend(f32_bytes[2:4])
        for v in golden.flatten():
            f32_bytes = struct.pack('f', float(v))
            golden_bytes.extend(f32_bytes[2:4])
        with open("./input_gradients.bin", "wb") as f:
            f.write(grad_bytes)
        with open("./input_features.bin", "wb") as f:
            f.write(features_bytes)
        with open("./golden.bin", "wb") as f:
            f.write(golden_bytes)
    else:
        data_grad.tofile("./input_gradients.bin")
        data_features.tofile("./input_features.bin")
        golden.tofile("./golden.bin")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python gen_data.py <shape> <dtype>")
        print("Example: python gen_data.py '(256)' float32")
        print("         python gen_data.py '(2, 128)' float16")
        exit(1)
    gen_golden_data(sys.argv[1], sys.argv[2])
