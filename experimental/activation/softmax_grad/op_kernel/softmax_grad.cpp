/**
 * This file is part of the OpenBOAT project at Nanjing University of Information Science & Technology(NUIST)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group,  Nanjing University of Information Science & Technology(NUIST).
 * All Rights Reserved.
 *
 * Authors (accounts):

 * - Yu Wenbin <@yu-fachen>
 * - Liang Ke <@gcw_QGCmxkgB>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file softmax_grad.cpp
 * \brief
 */
#include "softmax_grad.h"
#include "kernel_tiling/kernel_tiling.h"
#include "softmax_grad_tiling_key.h"

using namespace SoftmaxGrad;

enum class SoftmaxGradTilingKeyEnum : uint32_t {
    TILING_KEY_FP16 = 0,
    TILING_KEY_FP32 = 1,
    TILING_KEY_BF16 = 2,
};

template <uint32_t schMode>
__global__ __aicore__ void softmax_grad(GM_ADDR softmax,
                                        GM_ADDR grad_softmax,
                                        GM_ADDR grad_x,
                                        GM_ADDR workspace,
                                        GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SoftmaxGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(SoftmaxGradTilingData, tilingData, tiling);

    if constexpr (schMode == 0) {
        SoftmaxGradND<half> op;
        op.Init(softmax, grad_softmax, grad_x, workspace, &tilingData);
        op.Process();
    } else if constexpr (schMode == 1) {
        SoftmaxGradND<float> op;
        op.Init(softmax, grad_softmax, grad_x, workspace, &tilingData);
        op.Process();
    } else if constexpr (schMode == 2) {
        SoftmaxGradND<bfloat16_t> op;
        op.Init(softmax, grad_softmax, grad_x, workspace, &tilingData);
        op.Process();
    }
}

