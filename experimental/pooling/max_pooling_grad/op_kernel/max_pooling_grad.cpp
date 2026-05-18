/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhou Jianhua <@LePenseur>
 * - Su Tonghua <@sutonghua>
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
 * \file max_pooling_grad.cpp
 * \brief
 */

#include "max_pooling_grad.h"

template <uint32_t schMode>
__global__ __aicore__ void max_pooling_grad(
    GM_ADDR dy, GM_ADDR x, GM_ADDR y, GM_ADDR dx, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MaxPoolingGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(MaxPoolingGradTilingData, tilingData, tiling);

    if constexpr (schMode == MAXPOOL_GRAD_TPL_SCH_MODE_FP16) {
        NsMaxPoolingGrad::KernelMaxPoolingGrad<half> op;
        op.Init(dy, x, y, dx, &tilingData);
        op.Process();
    } else if constexpr (schMode == MAXPOOL_GRAD_TPL_SCH_MODE_FP32) {
        NsMaxPoolingGrad::KernelMaxPoolingGrad<float> op;
        op.Init(dy, x, y, dx, &tilingData);
        op.Process();
    }
}
