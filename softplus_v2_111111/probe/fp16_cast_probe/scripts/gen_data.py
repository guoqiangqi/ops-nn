#!/usr/bin/env python3
"""
SoftplusV2 FP16 Cast Probe - 测试数据生成
生成 fp16 输入数据和 fp32 精度的 golden 结果（转换为 fp16 保存）
"""

import numpy as np
import os

os.makedirs("input", exist_ok=True)
os.makedirs("output", exist_ok=True)

# 数据规格
total_length = 12160 * 8  # 97280 elements, matches TILE_LENGTH * 8
dtype = np.float16

# SoftplusV2 参数
beta = 1.0
threshold = 20.0

# 生成输入数据：混合正常值、接近0值、大值（触发threshold分支）
np.random.seed(42)
x = np.random.randn(total_length).astype(np.float32)
# 确保有些值触发 threshold 分支 (beta*x > threshold)
x[0:100] = np.random.uniform(25, 50, 100).astype(np.float32)
# 确保有些值接近0
x[100:200] = np.random.uniform(-0.01, 0.01, 100).astype(np.float32)
# 确保有些负值
x[200:300] = np.random.uniform(-10, -1, 100).astype(np.float32)

# 转为 fp16 保存（模拟实际输入）
x_fp16 = x.astype(np.float16)
x_fp16.tofile("input/input_x.bin")

# 计算 golden：使用 fp32 精度计算，但输入转为 fp16 再转回 fp32（模拟 Cast 路径）
x_for_golden = x_fp16.astype(np.float32)
beta_x = beta * x_for_golden
softplus = (1.0 / beta) * np.log(1.0 + np.exp(beta_x))
golden_fp32 = np.where(beta_x <= threshold, softplus, x_for_golden)
golden_fp16 = golden_fp32.astype(np.float16)
golden_fp16.tofile("output/golden.bin")

print(f"Generated test data: {total_length} elements, dtype={dtype}")
print(f"  input/input_x.bin: {x_fp16.shape}, {x_fp16.dtype}")
print(f"  output/golden.bin: {golden_fp16.shape}, {golden_fp16.dtype}")
print(f"  x range: [{x_fp16.min()}, {x_fp16.max()}]")
print(f"  golden range: [{golden_fp16.min()}, {golden_fp16.max()}]")
print(f"  threshold branch count: {np.sum(beta_x > threshold)}")
