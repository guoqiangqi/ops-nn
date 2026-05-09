#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
Generate golden data for softmax_cross_entropy_with_logits kernel UT.
"""

import numpy as np
import os
import sys

def generate_golden_data(shape, dtype, suffix=''):
    batch_size, class_num = shape
    
    if dtype == 'float16':
        np_dtype = np.float16
    elif dtype == 'float32':
        np_dtype = np.float32
    elif dtype == 'bfloat16':
        np_dtype = np.float32
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")
    
    features = np.random.randn(batch_size, class_num).astype(np_dtype)
    
    labels_idx = np.random.randint(0, class_num, size=(batch_size,))
    labels = np.zeros((batch_size, class_num), dtype=np_dtype)
    for i in range(batch_size):
        labels[i, labels_idx[i]] = 1.0
    
    features_float = features.astype(np.float32)
    labels_float = labels.astype(np.float32)
    
    max_features = np.max(features_float, axis=1, keepdims=True)
    exp_features = np.exp(features_float - max_features)
    softmax = exp_features / np.sum(exp_features, axis=1, keepdims=True)
    
    log_softmax = np.log(softmax + 1e-10)
    loss = -np.sum(labels_float * log_softmax, axis=1)
    
    backprop = softmax - labels_float
    
    if dtype == 'float16':
        loss = loss.astype(np.float16)
        backprop = backprop.astype(np.float16)
    elif dtype == 'bfloat16':
        loss = loss.astype(np.float32)
        backprop = backprop.astype(np.float32)
    
    features_file = f"{dtype}_features{suffix}.bin"
    labels_file = f"{dtype}_labels{suffix}.bin"
    features.astype(np_dtype).tofile(features_file)
    labels.astype(np_dtype).tofile(labels_file)
    
    loss_golden_file = f"{dtype}_loss_golden{suffix}.bin"
    backprop_golden_file = f"{dtype}_backprop_golden{suffix}.bin"
    loss.astype(np_dtype).tofile(loss_golden_file)
    backprop.astype(np_dtype).tofile(backprop_golden_file)
    
    print(f"Generated data for shape {shape}, dtype {dtype}")
    print(f"  Features shape: {features.shape}, dtype: {features.dtype}")
    print(f"  Labels shape: {labels.shape}, dtype: {labels.dtype}")
    print(f"  Loss shape: {loss.shape}, dtype: {loss.dtype}")
    print(f"  Backprop shape: {backprop.shape}, dtype: {backprop.dtype}")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python gen_data.py <shape> <dtype> [suffix]")
        print("  shape: e.g., '(128, 64)'")
        print("  dtype: 'float16' or 'float32' or 'bfloat16'")
        print("  suffix: optional suffix for file naming")
        sys.exit(1)
    
    shape_str = sys.argv[1]
    dtype = sys.argv[2]
    suffix = sys.argv[3] if len(sys.argv) > 3 else ''
    
    shape = eval(shape_str)
    
    generate_golden_data(shape, dtype, suffix)