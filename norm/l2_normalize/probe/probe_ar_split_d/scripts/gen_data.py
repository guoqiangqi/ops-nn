# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# ============================================================================
# l2_normalize AR_SPLIT_D 穿刺 —— 测试数据生成
# 场景：x.shape=[rows, cols]（默认 [8, 65536]）、fp16、axis=[1] 尾轴归约
# 注：golden 不在此处落盘（verify 时以 FP64 现算，避免 fp16 量化损失混入比对基准）
# ============================================================================

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

rows = int(os.environ.get("L2N_ROWS", "8"))
cols = int(os.environ.get("L2N_COLS", "65536"))

os.makedirs("input", exist_ok=True)
os.makedirs("output", exist_ok=True)

# 有限值随机输入（锁定 Golden 域：标准正态，含正负值；seed 固定保证可复现）
rng = np.random.default_rng(20260902)
x = rng.standard_normal((rows, cols)).astype(np.float16)

x.tofile("input/input_x.bin")
print(f"Generated: x.shape=[{rows}, {cols}], dtype=float16, axis=[1]")
print(f"  input/input_x.bin: {x.shape}, {x.dtype} ({x.nbytes} bytes)")
