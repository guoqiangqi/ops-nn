# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# ============================================================================
# l2_normalize ELEWISE 穿刺 —— 测试数据生成
# 场景：x.shape=[total]（默认 [4096]）、fp16、axis=[] 空 axis 逐元素
# 注：golden 不在此处落盘（verify 时以 FP64 现算，避免 fp16 量化损失混入比对基准）
# 输入注入锁定 Golden 域内的有限值边界模式（跨 sqrt(eps) 边界 / 全零 / fp16 近上溢 /
# subnormal），提高对掩码尾通道、Cast 精度路径的覆盖。
# ============================================================================

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

total = int(os.environ.get("L2N_TOTAL", "4096"))

os.makedirs("input", exist_ok=True)
os.makedirs("output", exist_ok=True)

# 有限值随机输入为主体（锁定 Golden 域：标准正态，含正负值；seed 固定保证可复现）
rng = np.random.default_rng(20260902)
x = rng.standard_normal(total).astype(np.float16)

# 注入边界值模式（均为有限值，锁定 Golden 域内；确定性位置，便于失败定位）：
k = max(total // 8, 1)
x[0:k] = np.linspace(-0.02, 0.02, k).astype(
    np.float16
)  # 跨 sqrt(eps)=0.01 边界（max 项切换点）
x[k : 2 * k] = 0.0  # 全零段（y = 0/sqrt(eps) = 0）
x[2 * k : 3 * k] = np.float16(60000.0)  # fp16 近上溢（先升 FP32 再平方不溢出）
x[3 * k : 4 * k] = np.float16(-60000.0)
x[4 * k : 5 * k] = np.float16(6e-8)  # fp16 最小 subnormal（x² 下溢 -> max(.,eps) 生效）
x[5 * k : 6 * k] = np.linspace(-1e-3, 1e-3, k).astype(
    np.float16
)  # 小值段（y = x/sqrt(eps) 线性区）
x[6 * k : 7 * k] = np.float16(1e4)  # 大值段（y = ±1）

x.tofile("input/input_x.bin")
print(f"Generated: x.shape=[{total}], dtype=float16, axis=[]")
print(f"  input/input_x.bin: {x.shape}, {x.dtype} ({x.nbytes} bytes)")
print(
    "  boundary segments: sqrt(eps)-crossing / zeros / +-60000 / subnormal / small / large"
)
