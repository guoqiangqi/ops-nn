/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file swish_grad.cpp
 * \brief
 */

#include "swish_grad.h"

enum class SwishGradTilingKey : uint32_t
{
    TILING_KEY_EXAMPLE_FLOAT = 0,
    TILING_KEY_EXAMPLE_FLOAT16 = 1,
    TILING_KEY_EXAMPLE_BFLOAT16 = 2,
};

template <uint32_t schMode>
__global__ __aicore__ void swish_grad(GM_ADDR grad, GM_ADDR x, GM_ADDR y, GM_ADDR grad_x, GM_ADDR scale, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SwishGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(SwishGradTilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(SwishGradTilingKey::TILING_KEY_EXAMPLE_FLOAT)) {
        MySwishGrad::SwishGrad<float> op;
        op.Init(grad, x, y, grad_x, scale, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(SwishGradTilingKey::TILING_KEY_EXAMPLE_FLOAT16)) {
        MySwishGrad::SwishGrad<float16_t> op;
        op.Init(grad, x, y, grad_x, scale, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(SwishGradTilingKey::TILING_KEY_EXAMPLE_BFLOAT16)) {
        MySwishGrad::SwishGrad<bfloat16_t> op;
        op.Init(grad, x, y, grad_x, scale, &tilingData);
        op.Process();
    }
}
