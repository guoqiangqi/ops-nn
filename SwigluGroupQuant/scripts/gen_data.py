# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# ============================================================================
# 测试数据生成脚本 - SwigluGroupQuant
# ============================================================================

import numpy as np
import os
import sys

os.makedirs("input", exist_ok=True)
os.makedirs("output", exist_ok=True)

# Add scripts dir to path for golden import
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
from golden import compute_golden, fp32_to_bf16

# 基准测试用例 (op_list_priority #17)
# 输入 [64, 4096] BF16
b, s = 1, 64  # 展平为 [64, 4096]
d = 4096
totalRows = b * s  # 64
totalElements = totalRows * d

# BF16 输入: 使用 float32 随机数，转为 bf16 存储
np.random.seed(42)
x_f32 = np.random.randn(totalElements).astype(np.float32)

# BF16 存储
x_bf16 = fp32_to_bf16(x_f32)
x_bf16.tofile("input/input_x.bin")

print(f"Generated test data:")
print(f"  input/input_x.bin: shape=[{totalRows},{d}] BF16, {x_bf16.nbytes} bytes")

# Generate golden data
golden_y, golden_scale, golden_yOrigin = compute_golden(
    x_bf16,
    quant_mode=3,
    group_size=128,
    dst_type_scale=448.0,
    output_origin=True
)

golden_y.tofile("output/golden_y.bin")
golden_scale.tofile("output/golden_scale.bin")
golden_yOrigin.tofile("output/golden_yOrigin.bin")

print(f"  output/golden_y.bin: shape=[{golden_y.shape[0]}], {golden_y.nbytes} bytes")
print(f"  output/golden_scale.bin: shape=[{golden_scale.shape[0]}], {golden_scale.nbytes} bytes")
print(f"  output/golden_yOrigin.bin: shape=[{golden_yOrigin.shape[0]}], {golden_yOrigin.nbytes} bytes")
print(f"  golden_y nonzero: {np.count_nonzero(golden_y)}")
print(f"  golden_scale range: [{golden_scale.min():.4f}, {golden_scale.max():.4f}]")
