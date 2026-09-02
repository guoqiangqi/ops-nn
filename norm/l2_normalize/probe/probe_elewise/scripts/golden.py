# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# ============================================================================
# l2_normalize ELEWISE 穿刺 —— FP64 golden（canndev 公式：先 max 后 sqrt）
#   axis=[] 空 axis：s = x²（不归约）
#   y = x / sqrt(max(x*x, eps))
# 与同族 grad 的 max(sqrt(·), eps) 顺序相反（公式顺序红线）。
# ============================================================================

import numpy as np


def compute_golden(x_f16, eps):
    """FP64 golden：x(fp16 读入) -> FP64 计算 -> fp16 输出（与 spec reference_oracle 的
    tensorflow cast float64 -> l2_normalize(axis=[], epsilon=eps) 结构等价，
    锁定 Golden 域内有限值输入）。"""
    x64 = x_f16.astype(np.float64)
    square = x64 * x64  # axis=[]：s = x²（空 axis 不归约）
    denominator = np.sqrt(np.maximum(square, eps))  # 先 max(sq, eps) 后 sqrt（红线）
    y = x64 / denominator
    return y.astype(np.float16)
