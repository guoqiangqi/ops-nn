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

using namespace AscendC;

using namespace NsSigmoidGrad;

enum class SigmoidGradTilingKey : uint32_t
{
    TILING_KEY_EXAMPLE_FLOAT = 0,
    TILING_KEY_EXAMPLE_HALF = 1,
    TILING_KEY_EXAMPLE_BFLOAT16 = 2,
};

extern "C" __global__ __aicore__ void sigmoid_grad(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SigmoidGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(SigmoidGradTilingData, tilingData, tiling);

    GM_ADDR userWs = nullptr;

#if __CCE_AICORE__ == 220
    if constexpr (schMode == static_cast<uint32_t>(SigmoidGradTilingKey::TILING_KEY_EXAMPLE_FLOAT)) {
        SigmoidGrad<float> op;
        op.Init(y, x, z, userWs, &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(SigmoidGradTilingKey::TILING_KEY_EXAMPLE_HALF)) {
        SigmoidGrad<half> op;
        op.Init(y, x, z, userWs, &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(SigmoidGradTilingKey::TILING_KEY_EXAMPLE_BFLOAT16)) {
        SigmoidGrad<bfloat16_t> op;
        op.Init(y, x, z, userWs, &tilingData);
        op.Process();
    }
#else
#endif
}
