/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Shi Xiangyang <@shi-xiangyang225>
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
 * \file average_pooling_grad.cpp
 * \brief AveragePoolingGrad kernel entry — 按 schMode 分派 dtype
 */

#include "average_pooling_grad.h"

template <uint32_t schMode>
__global__ __aicore__ void average_pooling_grad(GM_ADDR dy, GM_ADDR dx,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(AveragePoolingGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(AveragePoolingGradTilingData, tilingData, tiling);

    if constexpr (schMode == AVGPOOL_GRAD_TPL_SCH_MODE_FP16) {
        NsAveragePoolingGrad::AveragePoolingGrad<half> op;
        op.Init(dy, dx, &tilingData);
        op.Process();
    } else if constexpr (schMode == AVGPOOL_GRAD_TPL_SCH_MODE_BF16) {
        NsAveragePoolingGrad::AveragePoolingGrad<bfloat16_t> op;
        op.Init(dy, dx, &tilingData);
        op.Process();
    } else {
        NsAveragePoolingGrad::AveragePoolingGrad<float> op;
        op.Init(dy, dx, &tilingData);
        op.Process();
    }
}
