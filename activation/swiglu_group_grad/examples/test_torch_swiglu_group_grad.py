# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import logging

import torch

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# 参数设置
T = 8
H = 128
twoH = 2 * H

# 创建输入 tensor
grad_output = torch.randn(T, H, dtype=torch.float16).npu()
x = torch.randn(T, twoH, dtype=torch.float16).npu()
weight = torch.randn(T, 1, dtype=torch.float32).npu()
y_origin = torch.randn(T, H, dtype=torch.float16).npu()
group_index = torch.tensor([8], dtype=torch.int64).npu()

# 调用算子
grad_x, grad_weight = torch.ops.cann_ops_nn.swiglu_group_backward(
    grad_output,
    x,
    weight=weight,
    y_origin=y_origin,
    group_index=group_index,
    clamp_limit=7.0,
)

logger.info("grad_x shape: %s", grad_x.shape)
logger.info("grad_x dtype: %s", grad_x.dtype)
logger.info("grad_x[0, :10]: %s", grad_x[0, :10])
logger.info("grad_weight shape: %s", grad_weight.shape)
logger.info("grad_weight dtype: %s", grad_weight.dtype)
logger.info("grad_weight[0, :10]: %s", grad_weight[0, :10])
