#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
Generate golden data for softmax_cross_entropy_with_logits kernel UT.
"""

import numpy as np
import os
import sys

def generate_golden_data(shape, dtype, suffix=''):
    """
    Generate features, labels and golden output data.
    
    Args:
        shape: Tuple of (batch_size, class_num)
        dtype: 'float16' or 'float32' or 'bfloat16'
        suffix: Optional suffix for file naming
    """
    batch_size, class_num = shape
    
    # Generate input data
    if dtype == 'float16':
        np_dtype = np.float16
    elif dtype == 'float32':
        np_dtype = np.float32
    elif dtype == 'bfloat16':
        np_dtype = np.float32  # numpy doesn't support bfloat16 directly
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")
    
    # Generate features (logits) with random values
    features = np.random.randn(batch_size, class_num).astype(np_dtype)
    
    # Generate labels as softmax probabilities (normalized)
    # For simplicity, we use one-hot labels
    labels_idx = np.random.randint(0, class_num, size=(batch_size,))
    labels = np.zeros((batch_size, class_num), dtype=np_dtype)
    for i in range(batch_size):
        labels[i, labels_idx[i]] = 1.0
    
    # Compute golden output
    # Softmax: softmax(x) = exp(x) / sum(exp(x))
    features_float = features.astype(np.float32)
    labels_float = labels.astype(np.float32)
    
    # Compute softmax
    max_features = np.max(features_float, axis=1, keepdims=True)
    exp_features = np.exp(features_float - max_features)
    softmax = exp_features / np.sum(exp_features, axis=1, keepdims=True)
    
    # Compute loss: loss = -sum(labels * log(softmax))
    log_softmax = np.log(softmax + 1e-10)  # add small value to avoid log(0)
    loss = -np.sum(labels_float * log_softmax, axis=1)
    
    # Compute backprop: backprop = softmax - labels
    backprop = softmax - labels_float
    
    # Convert back to target dtype
    if dtype == 'float16':
        loss = loss.astype(np.float16)
        backprop = backprop.astype(np.float16)
    elif dtype == 'bfloat16':
        loss = loss.astype(np.float32)
        backprop = backprop.astype(np.float32)
    
    # Save input data
    features_file = f"{dtype}_features{suffix}.bin"
    labels_file = f"{dtype}_labels{suffix}.bin"
    features.astype(np_dtype).tofile(features_file)
    labels.astype(np_dtype).tofile(labels_file)
    
    # Save golden output data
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
    
    # Parse shape
    shape = eval(shape_str)
    
    generate_golden_data(shape, dtype, suffix)