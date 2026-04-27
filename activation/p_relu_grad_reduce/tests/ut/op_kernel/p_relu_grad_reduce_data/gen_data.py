#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.

import sys
import os
import numpy as np


def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip('(').strip(')')
    shape_list = [int(x) for x in shape_str.split(",")]
    return np.array(shape_list), shape_list


def prelu_grad_reduce_golden(grads, features, weights):
    """
    prelu_grad_reduce: reduce gradients for weight updates
    output_da = sum(grads * (features < 0) * features) over spatial dimensions
    """
    mask = features < 0
    grads_masked = grads * mask * features
    
    # Reduce over spatial dimensions (excluding channel dimension)
    if len(features.shape) == 4:
        # NCHW format, reduce over N, H, W
        da = np.sum(grads_masked, axis=(0, 2, 3))
    elif len(features.shape) == 2:
        da = np.sum(grads_masked, axis=0)
    else:
        da = np.sum(grads_masked)
    
    return da


def gen_data_and_golden(grads_shape_str, features_shape_str, weights_shape_str, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.float16
    }
    np_type = d_type_dict[d_type]
    grads_shape, _ = parse_str_to_shape_list(grads_shape_str)
    features_shape, _ = parse_str_to_shape_list(features_shape_str)
    weights_shape, _ = parse_str_to_shape_list(weights_shape_str)
    
    grads = np.random.uniform(-1, 1, np.prod(grads_shape)).reshape(grads_shape).astype(np_type)
    features = np.random.uniform(-2, 2, np.prod(features_shape)).reshape(features_shape).astype(np_type)
    weights = np.random.uniform(0.1, 0.5, np.prod(weights_shape)).reshape(weights_shape).astype(np_type)
    
    da_golden = prelu_grad_reduce_golden(
        grads.astype(np.float32),
        features.astype(np.float32),
        weights.astype(np.float32)
    ).astype(np_type)
    
    grads.astype(np_type).tofile(f"{d_type}_grads_input.bin")
    features.astype(np_type).tofile(f"{d_type}_features_input.bin")
    weights.astype(np_type).tofile(f"{d_type}_weights_input.bin")
    da_golden.astype(np_type).tofile(f"{d_type}_golden.bin")

if __name__ == "__main__":
    if len(sys.argv) < 5:
        print("Param num must be at least 5, actually is ", len(sys.argv))
        exit(1)
    
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])