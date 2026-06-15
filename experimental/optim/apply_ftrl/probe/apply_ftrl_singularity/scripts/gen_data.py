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
# 奇点穿刺测试数据生成 — TilingKey (FLOAT, PAD_TAIL=0, HAS_L1=1)
#
# 用法: python3 gen_data.py <case> [N] [seed]
#   <case> ∈ { nan_grad | accum0_pow | lr0 }（对应 spec.yaml extreme_inputs 3 条）
#   N      默认 8（spec 指定 [8]；32B 对齐 -> PAD_TAIL=0）
#
# 三类极端输入：
#   nan_grad   : grad 注入 1 个 NaN（inject_nan_one_element）-> NaN 沿元素传播到
#                accum/linear 输出。                                (nan_propagates)
#   accum0_pow : accum=grad=0 且 lr_power=0.5 -> accum_new=0，0^(-0.5)=+inf，
#                inf-inf=NaN -> linear 整张量 NaN。                  (produces_nan)
#   lr0        : lr=0 -> 除/乘 +inf；x_res/quadratic = inf/inf = NaN ->
#                var 整张量 NaN，linear 整张量 ±inf。                (produces_nan)
#
# fp32 全程，便于观察 Inf/NaN 而不受 fp16 溢出干扰。golden 复刻 kernel 链。
# ============================================================================

import os
import sys

import numpy as np

from golden import compute_golden_fp32

CASE = sys.argv[1] if len(sys.argv) > 1 else "nan_grad"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 8
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 2026
np.random.seed(SEED)

os.makedirs("input", exist_ok=True)
os.makedirs("output", exist_ok=True)

DT = np.float32

# ---- 良态基线（各 case 在此基础上注入奇点） ----
var = np.random.uniform(-1.0, 1.0, N).astype(DT)
accum = np.random.uniform(0.5, 2.0, N).astype(DT)      # >0 -> Ln 良定义
linear = np.random.uniform(-1.0, 1.0, N).astype(DT)
grad = np.random.uniform(-0.5, 0.5, N).astype(DT)
lr = np.array([0.1], dtype=DT)
l1 = np.array([0.01], dtype=DT)
l2 = np.array([0.01], dtype=DT)
lr_power = np.array([0.5], dtype=DT)

nan_idx = -1
if CASE == "nan_grad":
    # 注入单元素 NaN 到 grad（spec: inject_nan_one_element, target=grad）
    nan_idx = N // 2 if N > 1 else 0
    grad[nan_idx] = np.float32(np.nan)
elif CASE == "accum0_pow":
    # accum=0, grad=0, lr_power>0 -> accum_new=0 的负幂 = +inf；inf-inf=NaN
    accum[:] = 0.0
    grad[:] = 0.0
    lr_power = np.array([0.5], dtype=DT)
elif CASE == "lr0":
    # lr=0 -> 除零；1/lr=+inf
    lr = np.array([0.0], dtype=DT)
else:
    raise SystemExit(f"unknown case: {CASE} (expect nan_grad|accum0_pow|lr0)")

var.tofile("input/var.bin")
accum.tofile("input/accum.bin")
linear.tofile("input/linear.bin")
grad.tofile("input/grad.bin")
lr.tofile("input/lr.bin")
l1.tofile("input/l1.bin")
l2.tofile("input/l2.bin")
lr_power.tofile("input/lr_power.bin")

# golden（fp32，复刻 kernel 链，IEEE 语义）
g_var, g_accum, g_linear = compute_golden_fp32(
    var, accum, linear, grad, lr[0], l1[0], l2[0], lr_power[0])
g_var.astype(np.float32).tofile("output/golden_var.bin")
g_accum.astype(np.float32).tofile("output/golden_accum.bin")
g_linear.astype(np.float32).tofile("output/golden_linear.bin")


def cls_counts(a):
    a = a.astype(np.float64)
    return (int(np.sum(np.isnan(a))),
            int(np.sum(np.isposinf(a))),
            int(np.sum(np.isneginf(a))),
            int(np.sum(np.isfinite(a))))


print(f"[gen_data] case={CASE} N={N} seed={SEED} dtype=fp32 nan_idx={nan_idx} "
      f"(32B-aligned={N % 8 == 0})")
print(f"[gen_data] golden class (nan/+inf/-inf/finite):")
for name, g in (("var", g_var), ("accum", g_accum), ("linear", g_linear)):
    n, pi, ni, fi = cls_counts(g)
    print(f"           {name:7s} nan={n} +inf={pi} -inf={ni} finite={fi}")
