#!/usr/bin/env python3
"""
SoftplusV2 Beta Probe - 测试数据生成
验证 beta=0.5, threshold=20.0, invBeta=2.0 时 FP32 直算路径正确性
Shape: [1024]
"""

import numpy as np
import os

os.makedirs("input", exist_ok=True)
os.makedirs("output", exist_ok=True)

# 数据规格
total_length = 1024
dtype = np.float32

# SoftplusV2 参数
beta = 0.5
threshold = 20.0
inv_beta = 1.0 / beta  # 2.0

# 生成输入数据：混合多种场景
np.random.seed(42)
x = np.random.randn(total_length).astype(np.float32)

# 确保有些值触发 threshold 分支 (beta*x > threshold, i.e. x > 40)
x[0:50] = np.random.uniform(42, 80, 50).astype(np.float32)

# 确保有些值接近0（softplus(0) = (1/beta)*ln(2) = 2*ln(2) ~= 1.386）
x[50:100] = np.random.uniform(-0.01, 0.01, 50).astype(np.float32)

# 确保有些负值（softplus should still be positive）
x[100:150] = np.random.uniform(-10, -1, 50).astype(np.float32)

# 确保有些值在 threshold 边界附近 (beta*x ~= threshold, x ~= 40)
x[150:200] = np.random.uniform(38, 42, 50).astype(np.float32)

# 小正值（softplus ~= x for small positive x with beta=0.5）
x[200:250] = np.random.uniform(0.1, 5.0, 50).astype(np.float32)

x.tofile("input/input_x.bin")

# 计算 golden
beta_x = beta * x
softplus = inv_beta * np.log(1.0 + np.exp(beta_x))
golden = np.where(beta_x <= threshold, softplus, x).astype(np.float32)
golden.tofile("output/golden.bin")

print(f"Generated test data: {total_length} elements, dtype={dtype}")
print(f"  beta={beta}, threshold={threshold}, invBeta={inv_beta}")
print(f"  input/input_x.bin: {x.shape}, {x.dtype}")
print(f"  output/golden.bin: {golden.shape}, {golden.dtype}")
print(f"  x range: [{x.min():.4f}, {x.max():.4f}]")
print(f"  golden range: [{golden.min():.4f}, {golden.max():.4f}]")
print(f"  threshold branch count (beta*x > threshold): {np.sum(beta_x > threshold)}")
print(f"  softplus branch count (beta*x <= threshold): {np.sum(beta_x <= threshold)}")
