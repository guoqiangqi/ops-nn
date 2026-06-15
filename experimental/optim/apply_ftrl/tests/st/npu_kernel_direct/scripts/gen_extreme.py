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
# ApplyFtrl ST NPU 直调 — 极端输入数据生成（迭代三全覆盖：NaN/Inf 位置语义）
#
# 用法: python3 gen_extreme.py <dtype:fp16|fp32|bf16> <totalElements> <pattern> [seed]
#   pattern ∈ {nan_grad, accum_zero_pow, lr_zero}，对应 spec.yaml extreme_inputs 三例：
#     - nan_grad        : grad 注入 NaN（首/尾两元素）。accum_new=accum+grad^2 受污染，
#                         NaN 沿元素传播到 accum/linear 输出；var 经 |linear_t|>l1 门控（NaN
#                         比较为 false）回落到 0（与 fp64 golden np.where 一致）。
#                         spec machine_check: nan_propagates(axis=-1)。
#     - accum_zero_pow  : accum=0, grad=0, lr_power=0.5(>0)。accum_new=0 ⇒ 0^(-0.5)=+Inf，
#                         pow_new-pow_old=Inf-Inf=NaN ⇒ linear_t=NaN（整张量）；accum_new=0
#                         finite、var 门控为 0 finite（与 golden 一致）。
#                         spec machine_check: produces_nan(整张量)。
#     - lr_zero         : lr=0（除零）。invLr=1/0=+Inf ⇒ linear_t/quadratic 非有限（整张量）；
#                         accum_new=accum+grad^2 与 lr 无关 ⇒ accum finite（与 golden 一致）。
#                         spec machine_check: produces_nan(整张量)。
#
# 良态基底值域（accum>0、|linear_t| 远离 l1，参 gen_data.py），仅按 pattern 注入奇点，
# 使非奇点元素在 fp64 golden 与 NPU fp32 内核间稳定吻合（位置级 NaN/Inf 比对见 verify_extreme.py）。
# 三输出 fp64 高精度 golden（含 NaN/Inf）一并落盘（fp32 存储，NaN/Inf 在 fp32 可表示）。
# ============================================================================

import os
import sys

import numpy as np
import ml_dtypes

from golden import compute_golden

DTYPE_MAP = {
    "fp16": np.float16,
    "fp32": np.float32,
    "bf16": ml_dtypes.bfloat16,
}
PATTERNS = ("nan_grad", "accum_zero_pow", "lr_zero")

dtype_str = sys.argv[1] if len(sys.argv) > 1 else "fp32"
total_length = int(sys.argv[2]) if len(sys.argv) > 2 else 256
pattern = sys.argv[3] if len(sys.argv) > 3 else "nan_grad"
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 2026

if dtype_str not in DTYPE_MAP:
    print(f"[gen_extreme] ERROR: unknown dtype '{dtype_str}' (expect fp16|fp32|bf16)")
    sys.exit(1)
if pattern not in PATTERNS:
    print(f"[gen_extreme] ERROR: unknown pattern '{pattern}' (expect {PATTERNS})")
    sys.exit(1)
if total_length <= 0:
    print(f"[gen_extreme] ERROR: totalElements must be > 0 (got {total_length})")
    sys.exit(1)
DT = DTYPE_MAP[dtype_str]

np.random.seed(seed)
os.makedirs("input", exist_ok=True)
os.makedirs("output", exist_ok=True)

# 良态基底（与 gen_data.py 同分布）。
var = np.random.uniform(-1.0, 1.0, total_length).astype(DT)
accum = np.random.uniform(0.5, 2.0, total_length).astype(DT)
linear = np.random.uniform(-1.0, 1.0, total_length).astype(DT)
grad = np.random.uniform(-0.5, 0.5, total_length).astype(DT)
lr = np.array([0.1], dtype=DT)
l1 = np.array([0.01], dtype=DT)          # l1 != 0 -> 通用 sign+软阈值+门控路径（HAS_L1=1）
l2 = np.array([0.01], dtype=DT)
lr_power = np.array([0.5], dtype=DT)

# 记录预期奇点位置（verify_extreme.py 校验时仅作信息；判定以 golden 非有限 mask 为准）。
inject_idx = []

if pattern == "nan_grad":
    nan_val = DT(np.nan)
    inject_idx = sorted(set([min(3, total_length - 1), total_length - 1]))
    for i in inject_idx:
        grad[i] = nan_val
elif pattern == "accum_zero_pow":
    accum = np.zeros(total_length, dtype=DT)   # accum=0
    grad = np.zeros(total_length, dtype=DT)    # grad=0 -> accum_new=0
    lr_power = np.array([0.5], dtype=DT)        # lr_power>0 -> 0^(-0.5)=+Inf
    inject_idx = list(range(total_length))
elif pattern == "lr_zero":
    lr = np.array([0.0], dtype=DT)             # 除零
    inject_idx = list(range(total_length))

for name, arr in (("var", var), ("accum", accum), ("linear", linear), ("grad", grad),
                  ("lr", lr), ("l1", l1), ("l2", l2), ("lr_power", lr_power)):
    arr.tofile(f"input/{name}.bin")

# fp64 高精度 golden（允许产生 NaN/Inf，抑制告警），fp32 落盘。
with np.errstate(all="ignore"):
    g_var, g_accum, g_linear = compute_golden(var, accum, linear, grad,
                                              lr[0], l1[0], l2[0], lr_power[0])
g_var.astype(np.float32).tofile("output/golden_var.bin")
g_accum.astype(np.float32).tofile("output/golden_accum.bin")
g_linear.astype(np.float32).tofile("output/golden_linear.bin")


def nf(a):
    return int(np.sum(~np.isfinite(a)))


print(f"[gen_extreme] dtype={dtype_str} N={total_length} pattern={pattern} seed={seed} "
      f"l1={float(l1[0])} lr={float(lr[0])} lr_power={float(lr_power[0])}")
print(f"[gen_extreme] inject_idx(first/last)={inject_idx[:2]}{'...' if len(inject_idx) > 2 else ''} "
      f"count={len(inject_idx)}")
print(f"[gen_extreme] golden non-finite: var={nf(g_var)} accum={nf(g_accum)} linear={nf(g_linear)} "
      f"(of {total_length})")
