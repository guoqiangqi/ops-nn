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
# ApplyFtrl ST NPU 直调测试数据生成（多 dtype：fp16 / fp32 / bf16，迭代二汇合验证）
#
# 用法: python3 gen_data.py <dtype:fp16|fp32|bf16> <totalElements> <l1> [seed]
#   - dtype         : 张量/标量量化类型（与 kernel 读到的 GM 字节完全一致）。
#   - totalElements : var/accum/linear/grad 元素总数（非 256B 对齐元素数触发尾块 PAD_TAIL）。
#   - l1            : L1 正则系数（>0 走 sign+软阈值+gate 全路径；==0 走 l1==0 快路）。
#   - seed          : 随机种子（默认 2026）。
#
# 输入分布刻意取良态值域（accum>0 -> Ln 良定义；|linear_t| 远离 l1 与 0 -> 规避幂/除零奇点、
# gate 边界抖动、近零 golden 脆弱，参 probe/PROBE_SUMMARY.md #3 / 迭代二关键结论 #5），使各
# dtype MERE/MARE 比对稳定。三输出 var/accum/linear 的 fp64 高精度 golden 一并落盘（fp32 存储，
# 精度远高于 bf16/fp16/fp32 量化输出）。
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

dtype_str = sys.argv[1] if len(sys.argv) > 1 else "fp16"
total_length = int(sys.argv[2]) if len(sys.argv) > 2 else 4097
l1_val = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 2026

if dtype_str not in DTYPE_MAP:
    print(f"[gen_data] ERROR: unknown dtype '{dtype_str}' (expect fp16|fp32|bf16)")
    sys.exit(1)
DT = DTYPE_MAP[dtype_str]

np.random.seed(seed)
os.makedirs("input", exist_ok=True)
os.makedirs("output", exist_ok=True)

# 256B 对齐元素数（fp32: 64, fp16/bf16: 128）。
align_elems = 256 // np.dtype(DT).itemsize

if total_length == 0:
    # 空 Tensor：写 0 字节张量；标量仍写单值，golden 也为空。
    for name in ("var", "accum", "linear", "grad"):
        np.array([], dtype=DT).tofile(f"input/{name}.bin")
    np.array([0.1], dtype=DT).tofile("input/lr.bin")
    np.array([l1_val], dtype=DT).tofile("input/l1.bin")
    np.array([0.01], dtype=DT).tofile("input/l2.bin")
    np.array([0.5], dtype=DT).tofile("input/lr_power.bin")
    for name in ("var", "accum", "linear"):
        np.array([], dtype=np.float32).tofile(f"output/golden_{name}.bin")
    print(f"[gen_data] EMPTY tensor (total=0), dtype={dtype_str}, l1={l1_val}")
    sys.exit(0)

# 张量输入（良态值域），按目标 dtype 量化。
var = np.random.uniform(-1.0, 1.0, total_length).astype(DT)
accum = np.random.uniform(0.5, 2.0, total_length).astype(DT)   # accum > 0 -> Ln 良定义
linear = np.random.uniform(-1.0, 1.0, total_length).astype(DT)
grad = np.random.uniform(-0.5, 0.5, total_length).astype(DT)

# 标量输入（lr != 0），按目标 dtype 量化（bf16 同时穿刺标量借道 Cast，DESIGN §3.5）。
lr = np.array([0.1], dtype=DT)
l1 = np.array([l1_val], dtype=DT)
l2 = np.array([0.01], dtype=DT)
lr_power = np.array([0.5], dtype=DT)

for name, arr in (("var", var), ("accum", accum), ("linear", linear), ("grad", grad),
                  ("lr", lr), ("l1", l1), ("l2", l2), ("lr_power", lr_power)):
    arr.tofile(f"input/{name}.bin")

# fp64 高精度 golden（三输出），保存 fp32。golden 输入按目标 dtype 位读入（与 kernel 一致）。
g_var, g_accum, g_linear = compute_golden(var, accum, linear, grad,
                                          lr[0], l1[0], l2[0], lr_power[0])
g_var.astype(np.float32).tofile("output/golden_var.bin")
g_accum.astype(np.float32).tofile("output/golden_accum.bin")
g_linear.astype(np.float32).tofile("output/golden_linear.bin")

linear_t = g_linear
l1f = float(l1[0])
gate_pass = int(np.sum(np.abs(linear_t) > l1f))
near_zero_var = int(np.sum(np.abs(g_var) < 2e-3))
aligned = (total_length % align_elems == 0)
print(f"[gen_data] total={total_length} (256B-aligned={aligned}), "
      f"dtype={dtype_str}, seed={seed}, l1={l1f}")
print(f"[gen_data] gate |linear_t|>l1 pass={gate_pass}/{total_length} "
      f"({100.0 * gate_pass / total_length:.2f}%)  near-zero |var|<2e-3 count={near_zero_var}")
print(f"[gen_data] linear_t range=[{linear_t.min():.4f}, {linear_t.max():.4f}], "
      f"accum_new range=[{g_accum.min():.4f}, {g_accum.max():.4f}], "
      f"var range=[{g_var.min():.4f}, {g_var.max():.4f}]")
