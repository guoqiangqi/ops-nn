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
# 穿刺3 测试数据生成 — TilingKey (FLOAT16, PAD_TAIL=0, HAS_L1=1)
#   验证 scalar 0-D vs 1 元素 1-D 广播。
#
# 用法: python3 gen_data.py <totalElements> <scalar_form: 0d|1d> [seed]
#   - scalar_form=0d : lr/l1/l2/lr_power 生成为 0-D 标量 np.array(v, fp16)  -> shape ()
#   - scalar_form=1d : lr/l1/l2/lr_power 生成为 1 元素 1-D np.array([v], fp16) -> shape (1,)
#   两种形态 .tofile() 均写出恰好 1 个 fp16 元素 = 2 字节（GM 载荷一致）。
#   totalElements 取 64 的倍数 -> PAD_TAIL=0 对齐零开销路径。
#
# 输入分布刻意取良态值域（accum>0, lr!=0, |linear_t| 远离 l1），
# 既覆盖 sign+软阈值+L1 gate 全路径，又规避幂/除零奇点与 gate 边界抖动，
# 使 fp16 精度比对稳定。
# ============================================================================

import os
import sys

import numpy as np

from golden import compute_golden

total_length = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
scalar_form = sys.argv[2] if len(sys.argv) > 2 else "0d"
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 2026
np.random.seed(seed)

if scalar_form not in ("0d", "1d"):
    print(f"[gen_data] ERROR: scalar_form must be 0d|1d, got {scalar_form}")
    sys.exit(1)

os.makedirs("input", exist_ok=True)
os.makedirs("output", exist_ok=True)

DT = np.float16

# 张量输入（良态值域）
var = np.random.uniform(-1.0, 1.0, total_length).astype(DT)
accum = np.random.uniform(0.5, 2.0, total_length).astype(DT)        # accum > 0 -> Ln 良定义
linear = np.random.uniform(-1.0, 1.0, total_length).astype(DT)
grad = np.random.uniform(-0.5, 0.5, total_length).astype(DT)

# 标量基础值（lr != 0；l1 小正值，触发 sign+gate 但边界抖动概率极低）
lr_v, l1_v, l2_v, lrp_v = 0.1, 0.01, 0.01, 0.5


def make_scalar(v):
    """按 scalar_form 构造 0-D 或 [1] 1-D fp16 标量。"""
    if scalar_form == "0d":
        return np.array(v, dtype=DT)        # shape ()  -> 0-D
    return np.array([v], dtype=DT)          # shape (1,) -> 1 元素 1-D


lr = make_scalar(lr_v)
l1 = make_scalar(l1_v)
l2 = make_scalar(l2_v)
lr_power = make_scalar(lrp_v)

var.tofile("input/var.bin")
accum.tofile("input/accum.bin")
linear.tofile("input/linear.bin")
grad.tofile("input/grad.bin")
lr.tofile("input/lr.bin")
l1.tofile("input/l1.bin")
l2.tofile("input/l2.bin")
lr_power.tofile("input/lr_power.bin")

# 校验：无论 0-D 还是 [1]，标量 .bin 必须恰好 2 字节（1 fp16）。
for nm in ("lr", "l1", "l2", "lr_power"):
    sz = os.path.getsize(f"input/{nm}.bin")
    if sz != 2:
        print(f"[gen_data] ERROR: input/{nm}.bin size={sz} != 2 (1 fp16 element)")
        sys.exit(1)


def scalar_val(a):
    """0-D 与 [1] 统一取标量值。"""
    return float(np.ravel(a)[0])


# fp64 高精度 golden（三输出，标量广播到张量 shape），保存为 fp32（精度远高于 fp16）。
g_var, g_accum, g_linear = compute_golden(
    var, accum, linear, grad,
    scalar_val(lr), scalar_val(l1), scalar_val(l2), scalar_val(lr_power))
g_var.astype(np.float32).tofile("output/golden_var.bin")
g_accum.astype(np.float32).tofile("output/golden_accum.bin")
g_linear.astype(np.float32).tofile("output/golden_linear.bin")

linear_t = g_linear
gate_pass = int(np.sum(np.abs(linear_t) > l1_v))
print(f"[gen_data] total={total_length} (16-aligned={total_length % 16 == 0}, "
      f"64-aligned={total_length % 64 == 0}), dtype=fp16, scalar_form={scalar_form}, seed={seed}")
print(f"[gen_data] scalar shapes: lr.shape={lr.shape} l1.shape={l1.shape} "
      f"l2.shape={l2.shape} lr_power.shape={lr_power.shape} (each .bin = 2 bytes)")
print(f"[gen_data] gate |linear_t|>l1 pass={gate_pass}/{total_length} "
      f"({100.0 * gate_pass / total_length:.2f}%)  l1={l1_v}")
print(f"[gen_data] linear_t range=[{linear_t.min():.4f}, {linear_t.max():.4f}], "
      f"accum_new range=[{g_accum.min():.4f}, {g_accum.max():.4f}], "
      f"var range=[{g_var.min():.4f}, {g_var.max():.4f}]")
