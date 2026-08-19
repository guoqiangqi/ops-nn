/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_conv2d.cpp
 * \brief entry point for the fused conv1+conv2 operator
 */

#define K_MAX_SHAPE_DIM 0

#include "arch35/fused_conv2d_impl.h"

using namespace AscendC;

// Cube-only: there is no vector work in this operator at all.
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);

extern "C" __global__ __aicore__ void fused_conv2d(GM_ADDR x, GM_ADDR filter1, GM_ADDR bias1, GM_ADDR filter2,
                                                   GM_ADDR bias2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr) {
        return;
    }
    SetSysWorkspace(workspace);

    GET_TILING_DATA(tilingData, tiling);

    FusedConv2D::FusedConv2DKernel(x, filter1, bias1, filter2, bias2, y, tilingData.chunksPerCore,
                                   tilingData.chunkTotal);
}
