/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file smooth_l1_loss.cpp
 * \brief SmoothL1Loss kernel (element-wise, no reduction)
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch35/smooth_l1_loss.h"
#ifndef __CCE_KT_TEST__
#include "arch35/smooth_l1_loss_tiling_key.h"
#endif

using namespace AscendC;
using namespace SmoothL1Loss;

#ifdef __CCE_KT_TEST__
extern "C" __global__ __aicore__ void smooth_l1_loss(GM_ADDR predict, GM_ADDR label, GM_ADDR loss, GM_ADDR workspace,
                                                      GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(SmoothL1LossTilingData, tilingData, tiling);
    SmoothL1Loss::KernelSmoothL1Loss<DTYPE_PREDICT, float, 0> op;
    op.Init(predict, label, loss, &tilingData);
    op.Process();
}
#else
template <uint32_t schMode>
__global__ __aicore__ void smooth_l1_loss(GM_ADDR predict, GM_ADDR label, GM_ADDR loss, GM_ADDR workspace,
                                          GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SmoothL1LossTilingData);
    GET_TILING_DATA_WITH_STRUCT(SmoothL1LossTilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if constexpr (schMode == SMOOTHL1LOSS_TPL_SCH_MODE_FP32) {
        SmoothL1Loss::KernelSmoothL1Loss<float, float> op;
        op.Init(predict, label, loss, &tilingData);
        op.Process();
    } else if constexpr (schMode == SMOOTHL1LOSS_TPL_SCH_MODE_FP16) {
        SmoothL1Loss::KernelSmoothL1Loss<half, float> op;
        op.Init(predict, label, loss, &tilingData);
        op.Process();
    } else if constexpr (schMode == SMOOTHL1LOSS_TPL_SCH_MODE_BF16) {
        SmoothL1Loss::KernelSmoothL1Loss<bfloat16_t, float> op;
        op.Init(predict, label, loss, &tilingData);
        op.Process();
    }
}
#endif
