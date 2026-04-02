#!/usr/bin/env python3
"""
BF16 Cast Probe - 测试数据生成
生成 bf16 输入数据和 fp32 golden（PyTorch CPU fp32 计算）
"""

import numpy as np
import os
import struct

os.makedirs("input", exist_ok=True)
os.makedirs("output", exist_ok=True)

total_length = 8192
beta = 1.0
threshold = 20.0

# Generate random input in fp32, then convert to bf16
np.random.seed(42)
x_fp32 = np.random.uniform(-5.0, 25.0, total_length).astype(np.float32)

# Convert fp32 -> bf16 (truncate lower 16 bits of mantissa)
def fp32_to_bf16_bytes(arr):
    """Convert fp32 array to bf16 binary (take upper 16 bits of each fp32)"""
    raw = arr.tobytes()
    bf16_bytes = bytearray()
    for i in range(len(arr)):
        # bf16 is upper 16 bits of fp32
        bf16_bytes.extend(raw[i*4+2:i*4+4])
    return bytes(bf16_bytes)

def bf16_bytes_to_fp32(bf16_data, count):
    """Convert bf16 binary back to fp32 array for golden computation"""
    fp32_bytes = bytearray()
    for i in range(count):
        # Pad lower 16 bits with zeros
        fp32_bytes.extend(b'\x00\x00')
        fp32_bytes.extend(bf16_data[i*2:i*2+2])
    return np.frombuffer(bytes(fp32_bytes), dtype=np.float32)

# Save bf16 input
bf16_data = fp32_to_bf16_bytes(x_fp32)
with open("input/input_x.bin", "wb") as f:
    f.write(bf16_data)

# Compute golden using the actual bf16 values (round-tripped through bf16)
x_bf16_as_fp32 = bf16_bytes_to_fp32(bf16_data, total_length)

# SoftplusV2 golden: compute in fp32
beta_x = beta * x_bf16_as_fp32
softplus_result = (1.0 / beta) * np.log(1.0 + np.exp(beta_x))
golden_fp32 = np.where(beta_x <= threshold, softplus_result, x_bf16_as_fp32)

# Convert golden to bf16 for comparison (this is what the kernel outputs)
golden_bf16 = fp32_to_bf16_bytes(golden_fp32.astype(np.float32))
with open("output/golden.bin", "wb") as f:
    f.write(golden_bf16)

# Also save fp32 golden for more precise verification
golden_fp32.astype(np.float32).tofile("output/golden_fp32.bin")

print(f"Generated BF16 probe data: {total_length} elements")
print(f"  beta={beta}, threshold={threshold}")
print(f"  input/input_x.bin: {total_length} bf16 elements ({total_length*2} bytes)")
print(f"  output/golden.bin: {total_length} bf16 elements ({total_length*2} bytes)")
print(f"  output/golden_fp32.bin: {total_length} fp32 elements (for reference)")
print(f"  x range: [{x_bf16_as_fp32.min():.4f}, {x_bf16_as_fp32.max():.4f}]")
print(f"  golden range: [{golden_fp32.min():.4f}, {golden_fp32.max():.4f}]")
