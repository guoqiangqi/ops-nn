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
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */
#include "hinge_loss.h"

#ifdef __CCE_KT_TEST__
template <uint32_t schMode>
#else
extern "C"
#endif
__global__ __aicore__ void hinge_loss(GM_ADDR predict, GM_ADDR target, GM_ADDR loss, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(HingeLossTilingData);
    GET_TILING_DATA_WITH_STRUCT(HingeLossTilingData, tilingData, tiling);

#ifdef __CCE_KT_TEST__
    if constexpr (schMode == 0) {
        NsHingeLoss::HingeLoss<float> op;
        op.Init(predict, target, loss, &tilingData);
        op.Process();
    } else if constexpr (schMode == 1) {
        NsHingeLoss::HingeLoss<half> op;
        op.Init(predict, target, loss, &tilingData);
        op.Process();
    } else if constexpr (schMode == 2) {
        NsHingeLoss::HingeLoss<bfloat16_t> op;
        op.Init(predict, target, loss, &tilingData);
        op.Process();
    }
#else
    NsHingeLoss::HingeLoss<DTYPE_PREDICT> op;
    op.Init(predict, target, loss, &tilingData);
    op.Process();
#endif
}
