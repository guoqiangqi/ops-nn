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
 * \file group_normalization_grad.cpp
 * \brief
 */

#include "group_normalization_grad_tiling_key.h"
#include "group_normalization_grad.h"
using namespace AscendC;

template <typename DTYPE_GRADIENTS, uint32_t schMode>
__global__ __aicore__ void group_normalization_grad(GM_ADDR x, GM_ADDR dy, GM_ADDR gamma, GM_ADDR mean, GM_ADDR rstd,
    GM_ADDR dx, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(GroupNormalizationGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(GroupNormalizationGradTilingData, tilingData, tiling);
    NsGroupNormalizationGrad::KernelGroupNormalizationGrad<DTYPE_GRADIENTS> op;
    op.Init(x, dy, gamma, mean, rstd, dx, tilingData.groupElemNum, tilingData.groupCount,
        tilingData.smallCoreGroupNum, tilingData.bigCoreGroupNum, tilingData.finalBigGroupTileNum,
        tilingData.finalSmallGroupTileNum, tilingData.tileDataNum, tilingData.alignedTileDataNum,
        tilingData.tailDataNum, tilingData.tailBlockNum,
        tilingData.groupElemNumFloat, tilingData.groupElemNumReciprocal);
    op.Process();
}
