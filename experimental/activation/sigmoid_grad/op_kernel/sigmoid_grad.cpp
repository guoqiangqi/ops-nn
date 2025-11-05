/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sigmoid_grad.cpp
 * \brief SigmoidGrad kernel entry point
 */

#include "sigmoid_grad.h"

enum class SigmoidGradTilingKey : uint32_t
{
    TILING_KEY_FP16 = 0,
    TILING_KEY_FP32 = 1,
    TILING_KEY_BF16 = 2,
};

template <uint32_t schMode>
__global__ __aicore__ void sigmoid_grad(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SigmoidGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(SigmoidGradTilingData, tilingData, tiling);
    
    if constexpr (schMode == static_cast<uint32_t>(SigmoidGradTilingKey::TILING_KEY_FP16)) {
        NsSigmoidGrad::SigmoidGrad<half> op;
        op.Init(x, y, z, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(SigmoidGradTilingKey::TILING_KEY_FP32)) {
        NsSigmoidGrad::SigmoidGrad<float> op;
        op.Init(x, y, z, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(SigmoidGradTilingKey::TILING_KEY_BF16)) {
        NsSigmoidGrad::SigmoidGrad<bfloat16_t> op;
        op.Init(x, y, z, &tilingData);
        op.Process();
    }
}
