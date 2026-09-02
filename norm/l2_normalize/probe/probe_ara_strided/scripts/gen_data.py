# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# ============================================================================
# l2_normalize ARA_STRIDED 穿刺 —— 测试数据生成
# 场景：x.shape=[a1, r, a0]（默认 [4, 64, 128]）、fp16、axis=[1]（R 非尾轴归约）
# L2N_PATTERN:
#   randn     标准正态有限值随机（锁定 Golden 域；seed 固定可复现）
#   eps_floor 全 1e-4：平方和(6.4e-7) < eps(1e-4) -> 公式顺序判别（先 max 后 sqrt 得 0.01；
#             若误为 sqrt 后 max 则得 1.0，超容差即被捕获）
#   fp16_max  全 60000.0：fp16 平方上溢边界（60000^2=3.6e9 > 65504），验证 FP32 升精度路径
# 注：golden 不在此处落盘（verify 时以 FP64 现算，避免 fp16 量化损失混入比对基准）
# ============================================================================

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

a1 = int(os.environ.get("L2N_A1", "4"))
r = int(os.environ.get("L2N_R", "64"))
a0 = int(os.environ.get("L2N_A0", "128"))
pattern = os.environ.get("L2N_PATTERN", "randn")

os.makedirs("input", exist_ok=True)
os.makedirs("output", exist_ok=True)

shape = (a1, r, a0)
if pattern == "eps_floor":
    x = np.full(shape, 1e-4, dtype=np.float16)
elif pattern == "fp16_max":
    x = np.full(shape, 60000.0, dtype=np.float16)
else:
    # 有限值随机输入（锁定 Golden 域：标准正态，含正负值；seed 固定保证可复现）
    rng = np.random.default_rng(20260902)
    x = rng.standard_normal(shape).astype(np.float16)

x.tofile("input/input_x.bin")
print(
    f"Generated: x.shape=[{a1}, {r}, {a0}], dtype=float16, axis=[1], pattern={pattern}"
)
print(f"  input/input_x.bin: {x.shape}, {x.dtype} ({x.nbytes} bytes)")
