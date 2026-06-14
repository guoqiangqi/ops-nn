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
# ApplyFtrl 模板穿刺 (apply_ftrl_fp16_empty) —— 非空对照场景 B 输入 + golden 生成
#
# 空 Tensor 场景 A 不需要输入数据 (kernel 短路, host 用哨兵缓冲自检)。
# 场景 B: shape [2,3]=6 元素 fp16, 完整 FTRL, golden 在 fp64 上按 spec 公式实现。
# ============================================================================

import os
import numpy as np

os.makedirs("input", exist_ok=True)
os.makedirs("output", exist_ok=True)

DT = np.float16

# 选值规避奇点: accum>0、lr!=0、l1>0 (走 HAS_L1=1 sign+gate 路径)、lr_power=-0.5 (标准 FTRL: accum^0.5)。
var     = np.array([0.5, -0.3, 1.0, -1.5, 0.2, -0.8], dtype=DT)
accum   = np.array([0.4,  0.9, 1.2,  0.6, 1.5,  0.3], dtype=DT)
linear  = np.array([0.1, -0.2, 0.5, -0.7, 0.3, -0.4], dtype=DT)
grad    = np.array([0.2,  0.5, -0.3, 0.8, -0.6, 0.1], dtype=DT)
lr       = np.array([0.1],  dtype=DT)
l1       = np.array([0.15], dtype=DT)
l2       = np.array([0.1],  dtype=DT)
lr_power = np.array([-0.5], dtype=DT)

var.tofile("input/var.bin")
accum.tofile("input/accum.bin")
linear.tofile("input/linear.bin")
grad.tofile("input/grad.bin")
lr.tofile("input/lr.bin")
l1.tofile("input/l1.bin")
l2.tofile("input/l2.bin")
lr_power.tofile("input/lr_power.bin")


def compute_golden(var, accum, linear, grad, lr, l1, l2, lr_power):
    # 与 kernel 一致: fp16 输入 -> fp32/fp64 内算 -> fp16 输出 (spec accumulator_dtype=float32)。
    v = var.astype(np.float64)
    a = accum.astype(np.float64)
    ln = linear.astype(np.float64)
    g = grad.astype(np.float64)
    s_lr = float(lr[0])
    s_l1 = float(l1[0])
    s_l2 = float(l2[0])
    s_lrp = float(lr_power[0])

    accum_new = a + g * g
    pow_new = accum_new ** (-s_lrp)     # = exp(-lr_power * ln(accum_new)), accum_new>0
    pow_old = a ** (-s_lrp)
    linear_t = ln + g - ((pow_new - pow_old) / s_lr) * v
    quadratic = pow_new / s_lr + 2.0 * s_l2
    x_res = np.sign(linear_t) * s_l1 - linear_t
    var_new = np.where(np.abs(linear_t) > s_l1, x_res / quadratic, 0.0)

    return (var_new.astype(DT), accum_new.astype(DT), linear_t.astype(DT))


g_var, g_accum, g_linear = compute_golden(var, accum, linear, grad, lr, l1, l2, lr_power)
g_var.tofile("output/golden_var.bin")
g_accum.tofile("output/golden_accum.bin")
g_linear.tofile("output/golden_linear.bin")

print("生成场景 B 数据: 6 元素 fp16")
print("  golden_var   =", g_var.astype(np.float32))
print("  golden_accum =", g_accum.astype(np.float32))
print("  golden_linear=", g_linear.astype(np.float32))
