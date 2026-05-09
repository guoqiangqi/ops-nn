#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
Compare kernel output with golden data for softmax_cross_entropy_with_logits.
"""

import numpy as np
import os
import sys

def compare_data(dtype, suffix=''):
    """
    Compare kernel output with golden data.
    
    Args:
        dtype: 'float16' or 'float32' or 'bfloat16'
        suffix: Optional suffix for file naming
    """
    # Determine numpy dtype
    if dtype == 'float16':
        np_dtype = np.float16
        atol = 1e-3
        rtol = 1e-2
    elif dtype == 'float32':
        np_dtype = np.float32
        atol = 1e-5
        rtol = 1e-4
    elif dtype == 'bfloat16':
        np_dtype = np.float32  # numpy doesn't support bfloat16 directly
        atol = 1e-2
        rtol = 1e-1
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")
    
    # Compare loss output
    loss_output_file = f"{dtype}_loss_output{suffix}.bin"
    loss_golden_file = f"{dtype}_loss_golden{suffix}.bin"
    
    if not os.path.exists(loss_output_file):
        print(f"Error: Loss output file {loss_output_file} not found")
        return False
    
    if not os.path.exists(loss_golden_file):
        print(f"Error: Loss golden file {loss_golden_file} not found")
        return False
    
    loss_output = np.fromfile(loss_output_file, dtype=np_dtype)
    loss_golden = np.fromfile(loss_golden_file, dtype=np_dtype)
    
    if loss_output.shape != loss_golden.shape:
        print(f"Error: Loss shape mismatch - output: {loss_output.shape}, golden: {loss_golden.shape}")
        return False
    
    loss_diff = np.abs(loss_output - loss_golden)
    loss_max_diff = np.max(loss_diff)
    loss_mean_diff = np.mean(loss_diff)
    
    loss_match = np.allclose(loss_output, loss_golden, atol=atol, rtol=rtol)
    
    print(f"Loss comparison:")
    print(f"  Shape: {loss_output.shape}")
    print(f"  Max diff: {loss_max_diff}")
    print(f"  Mean diff: {loss_mean_diff}")
    print(f"  Match: {loss_match}")
    
    # Compare backprop output
    backprop_output_file = f"{dtype}_backprop_output{suffix}.bin"
    backprop_golden_file = f"{dtype}_backprop_golden{suffix}.bin"
    
    if not os.path.exists(backprop_output_file):
        print(f"Error: Backprop output file {backprop_output_file} not found")
        return False
    
    if not os.path.exists(backprop_golden_file):
        print(f"Error: Backprop golden file {backprop_golden_file} not found")
        return False
    
    backprop_output = np.fromfile(backprop_output_file, dtype=np_dtype)
    backprop_golden = np.fromfile(backprop_golden_file, dtype=np_dtype)
    
    if backprop_output.shape != backprop_golden.shape:
        print(f"Error: Backprop shape mismatch - output: {backprop_output.shape}, golden: {backprop_golden.shape}")
        return False
    
    backprop_diff = np.abs(backprop_output - backprop_golden)
    backprop_max_diff = np.max(backprop_diff)
    backprop_mean_diff = np.mean(backprop_diff)
    
    backprop_match = np.allclose(backprop_output, backprop_golden, atol=atol, rtol=rtol)
    
    print(f"Backprop comparison:")
    print(f"  Shape: {backprop_output.shape}")
    print(f"  Max diff: {backprop_max_diff}")
    print(f"  Mean diff: {backprop_mean_diff}")
    print(f"  Match: {backprop_match}")
    
    overall_match = loss_match and backprop_match
    print(f"\nOverall match: {overall_match}")
    
    return overall_match

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python compare_data.py <dtype> [suffix]")
        print("  dtype: 'float16' or 'float32' or 'bfloat16'")
        print("  suffix: optional suffix for file naming")
        sys.exit(1)
    
    dtype = sys.argv[1]
    suffix = sys.argv[2] if len(sys.argv) > 2 else ''
    
    match = compare_data(dtype, suffix)
    
    if not match:
        print("Test FAILED!")
        sys.exit(1)
    else:
        print("Test PASSED!")
        sys.exit(0)