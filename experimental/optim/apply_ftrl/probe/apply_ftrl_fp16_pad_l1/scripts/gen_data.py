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
# 穿刺测试数据生成 — TilingKey (FLOAT16, PAD_TAIL=1, HAS_L1=1)
#
# 用法: python3 gen_data.py <totalElements>
#   非 256B(=128 fp16)倍数的 totalElements 触发尾块 PAD_TAIL 路径。
#
# 输入分布刻意取良态值域（accum>0, lr!=0, |linear_t| 远离 l1），
# 既覆盖 sign+软阈值+L1 gate 全路径，又规避幂/除零奇点与 gate 边界抖动，
# 使 fp16 精度比对稳定。
# ============================================================================

import os
import sys

import numpy as np

from golden import compute_golden

total_length = int(sys.argv[1]) if len(sys.argv) > 1 else 4097
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 2026
np.random.seed(seed)

os.makedirs("input", exist_ok=True)
os.makedirs("output", exist_ok=True)

DT = np.float16

# 张量输入（良态值域）
var = np.random.uniform(-1.0, 1.0, total_length).astype(DT)
accum = np.random.uniform(0.5, 2.0, total_length).astype(DT)        # accum > 0 -> Ln 良定义
linear = np.random.uniform(-1.0, 1.0, total_length).astype(DT)
grad = np.random.uniform(-0.5, 0.5, total_length).astype(DT)

# 标量输入（lr != 0；l1 小正值，触发 sign+gate 但边界抖动概率极低）
lr = np.array([0.1], dtype=DT)
l1 = np.array([0.01], dtype=DT)
l2 = np.array([0.01], dtype=DT)
lr_power = np.array([0.5], dtype=DT)

var.tofile("input/var.bin")
accum.tofile("input/accum.bin")
linear.tofile("input/linear.bin")
grad.tofile("input/grad.bin")
lr.tofile("input/lr.bin")
l1.tofile("input/l1.bin")
l2.tofile("input/l2.bin")
lr_power.tofile("input/lr_power.bin")

# fp64 高精度 golden（三输出），保存为 fp32（精度远高于 fp16，不污染比对）
g_var, g_accum, g_linear = compute_golden(var, accum, linear, grad,
                                          lr[0], l1[0], l2[0], lr_power[0])
g_var.astype(np.float32).tofile("output/golden_var.bin")
g_accum.astype(np.float32).tofile("output/golden_accum.bin")
g_linear.astype(np.float32).tofile("output/golden_linear.bin")

# 报告 gate 命中分布，确认确实走了 sign+gate 全路径
linear_t = g_linear
gate_pass = int(np.sum(np.abs(linear_t) > float(l1[0])))
print(f"[gen_data] total={total_length} (256B-aligned={total_length % 128 == 0}), "
      f"dtype=fp16, seed={seed}")
print(f"[gen_data] gate |linear_t|>l1 pass={gate_pass}/{total_length} "
      f"({100.0 * gate_pass / total_length:.2f}%)  l1={float(l1[0])}")
print(f"[gen_data] linear_t range=[{linear_t.min():.4f}, {linear_t.max():.4f}], "
      f"accum_new range=[{g_accum.min():.4f}, {g_accum.max():.4f}], "
      f"var range=[{g_var.min():.4f}, {g_var.max():.4f}]")
