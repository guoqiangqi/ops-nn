#!/usr/bin/env python3
"""
Threshold Probe - Test data generation
Generates fp32 input data and fp32 golden (PyTorch CPU fp32 computation)

Parameters: beta=1.0, threshold=10.0, shape=[1024]
Input range: [-5.0, 25.0] to ensure both branches are exercised:
  - Elements where beta*x <= 10.0: softplus branch
  - Elements where beta*x > 10.0: linear branch (y=x)
"""

import numpy as np
import os

os.makedirs("input", exist_ok=True)
os.makedirs("output", exist_ok=True)

total_length = 1024
beta = 1.0
threshold = 10.0

# Generate random input covering both branches
np.random.seed(42)
x = np.random.uniform(-5.0, 25.0, total_length).astype(np.float32)

# Save fp32 input
x.tofile("input/input_x.bin")

# Compute golden in fp32
beta_x = beta * x
softplus_result = (1.0 / beta) * np.log(1.0 + np.exp(beta_x))
golden = np.where(beta_x <= threshold, softplus_result, x).astype(np.float32)

# Save fp32 golden
golden.tofile("output/golden.bin")

# Statistics
linear_count = np.sum(beta_x > threshold)
softplus_count = np.sum(beta_x <= threshold)

print(f"Generated threshold probe data: {total_length} fp32 elements")
print(f"  beta={beta}, threshold={threshold}")
print(f"  input/input_x.bin: {total_length} fp32 elements ({total_length*4} bytes)")
print(f"  output/golden.bin: {total_length} fp32 elements ({total_length*4} bytes)")
print(f"  x range: [{x.min():.4f}, {x.max():.4f}]")
print(f"  golden range: [{golden.min():.4f}, {golden.max():.4f}]")
print(f"  Branch coverage: softplus={softplus_count} ({100*softplus_count/total_length:.1f}%), "
      f"linear={linear_count} ({100*linear_count/total_length:.1f}%)")
