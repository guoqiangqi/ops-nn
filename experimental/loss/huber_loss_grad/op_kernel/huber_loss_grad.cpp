/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Pei Haobo<@xiaopei-1>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file huber_loss_grad.cpp
 * \brief HuberLossGrad算子的kernel入口函数
 *
 * 根据tiling key(数据类型)分发到对应的模板实现。
 */

#include "huber_loss_grad.h"

enum class HuberLossGradTilingKey : uint32_t
{
    TILING_KEY_FLOAT = 0,
    TILING_KEY_FLOAT16 = 1,
    TILING_KEY_BF16 = 2,
};

template <uint32_t schMode>
__global__ __aicore__ void huber_loss_grad(GM_ADDR predictions, GM_ADDR targets,
                                           GM_ADDR grad_output, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(HuberLossGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(HuberLossGradTilingData, tilingData, tiling);

    if constexpr (schMode == static_cast<uint32_t>(HuberLossGradTilingKey::TILING_KEY_FLOAT)) {
        NsHuberLossGrad::KernelHuberLossGrad<float> op;
        op.Init(predictions, targets, grad_output, workspace, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(HuberLossGradTilingKey::TILING_KEY_FLOAT16)) {
        NsHuberLossGrad::KernelHuberLossGrad<half> op;
        op.Init(predictions, targets, grad_output, workspace, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(HuberLossGradTilingKey::TILING_KEY_BF16)) {
        NsHuberLossGrad::KernelHuberLossGrad<bfloat16_t> op;
        op.Init(predictions, targets, grad_output, workspace, &tilingData);
        op.Process();
    }
}
