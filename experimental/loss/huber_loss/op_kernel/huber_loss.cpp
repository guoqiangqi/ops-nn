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
#include "huber_loss.h"

#ifndef DTYPE_PREDICTIONS
#define DTYPE_PREDICTIONS half
#endif

extern "C" __global__ __aicore__ void huber_loss(GM_ADDR predictions, GM_ADDR targets, GM_ADDR loss, GM_ADDR workspace,
                                                 GM_ADDR tiling)
{
    (void)workspace;
    REGISTER_TILING_DEFAULT(HuberLossTilingData);
    GET_TILING_DATA_WITH_STRUCT(HuberLossTilingData, tilingData, tiling);
    NsHuberLoss::KernelHuberLoss<DTYPE_PREDICTIONS> op;
    op.Init(predictions, targets, loss, &tilingData);
    op.Process();
}
