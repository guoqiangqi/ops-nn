# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# ============================================================================
# ApplyFtrl 模板穿刺测试数据生成 —— TilingKey (FLOAT16, PAD_TAIL=0, HAS_L1=0)
#   - dtype = float16；total_elements 为 16 的整数倍（PAD_TAIL=0 对齐尾块）
#   - l1 = 0（HAS_L1=0 快路）；accum>0、lr!=0（避开 _pow / Div 奇点）
#   - golden 用 fp64 计算（快路 + 通用路径双算，断言数值一致）
# ============================================================================

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from golden import ftrl_general, ftrl_fastpath

os.makedirs("input", exist_ok=True)
os.makedirs("output", exist_ok=True)

np.random.seed(2026)

# 需与 op_host/apply_ftrl.asc main 中的 totalElements 保持一致。
total_length = 8192
assert total_length % 16 == 0, "PAD_TAIL=0 要求 total_length 为 fp16 ubBlockSize(16) 整数倍"

# 标量（HAS_L1=0：l1=0）。lr!=0、l2>=0、lr_power 典型 0.5。
lr_val = np.float16(0.5)
l1_val = np.float16(0.0)
l2_val = np.float16(0.1)
lr_power_val = np.float16(0.5)

# 张量输入（O(1) 量级，fp16 友好；accum>0 避免 Ln(0)）。
var = np.random.uniform(-1.0, 1.0, total_length).astype(np.float16)
accum = np.random.uniform(0.5, 1.5, total_length).astype(np.float16)
linear = np.random.uniform(-1.0, 1.0, total_length).astype(np.float16)
grad = np.random.uniform(-0.5, 0.5, total_length).astype(np.float16)

# 保存输入（fp16，kernel 直接读取这些字节）。
var.tofile("input/var.bin")
accum.tofile("input/accum.bin")
linear.tofile("input/linear.bin")
grad.tofile("input/grad.bin")
np.array([lr_val], dtype=np.float16).tofile("input/lr.bin")
np.array([l1_val], dtype=np.float16).tofile("input/l1.bin")
np.array([l2_val], dtype=np.float16).tofile("input/l2.bin")
np.array([lr_power_val], dtype=np.float16).tofile("input/lr_power.bin")

# golden（fp64），通用路径 + 快路双算确认快路化简正确。
g_var_gen, g_accum_gen, g_lin_gen = ftrl_general(
    var, accum, linear, grad, lr_val, l1_val, l2_val, lr_power_val)
g_var_fast, g_accum_fast, g_lin_fast = ftrl_fastpath(
    var, accum, linear, grad, lr_val, l1_val, l2_val, lr_power_val)

# 快路 vs 通用路径（l1=0）应数值一致 —— 验证 DESIGN §3.1 化简推导。
dv = float(np.max(np.abs(g_var_fast - g_var_gen)))
da = float(np.max(np.abs(g_accum_fast - g_accum_gen)))
dl = float(np.max(np.abs(g_lin_fast - g_lin_gen)))
print(f"[fastpath==general (l1=0)] max|dvar|={dv:.3e} max|daccum|={da:.3e} max|dlinear|={dl:.3e}")
assert dv == 0.0 and da == 0.0 and dl == 0.0, \
    "HAS_L1=0 快路与通用路径(l1=0)golden 不一致，快路化简推导错误！"

# 以快路 golden 作为标杆（fp32 落盘，作为高精度参考）。
g_var_fast.astype(np.float32).tofile("output/golden_var.bin")
g_accum_fast.astype(np.float32).tofile("output/golden_accum.bin")
g_lin_fast.astype(np.float32).tofile("output/golden_linear.bin")

print(f"Generated: total={total_length} fp16; lr={float(lr_val)} l1={float(l1_val)} "
      f"l2={float(l2_val)} lr_power={float(lr_power_val)}")
print(f"  golden var   range [{g_var_fast.min():.4f}, {g_var_fast.max():.4f}]")
print(f"  golden accum range [{g_accum_fast.min():.4f}, {g_accum_fast.max():.4f}]")
print(f"  golden lin   range [{g_lin_fast.min():.4f}, {g_lin_fast.max():.4f}]")
