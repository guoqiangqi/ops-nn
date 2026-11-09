/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QUANT_MAX_V2_DYNAMIC_KERNEL_H
#define QUANT_MAX_V2_DYNAMIC_KERNEL_H

#include "quant_max_v2_dynamic_group_regbase.h"
#include "quant_max_v2_dynamic_tensor_regbase.h"

namespace NsQuantMaxV2 {

// Scene 3: dynamic per-group (groupList, main scene). Two passes with the
// scale merge in between; amax is a mandatory output.
template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void RunDynamicGroupKernel(const QuantMaxV2TilingData* tilingData, GM_ADDR x, GM_ADDR scale,
                                             GM_ADDR groupList, GM_ADDR y, GM_ADDR amax, GM_ADDR yScale,
                                             GM_ADDR workspace)
{
    QuantMaxV2DynamicGroupRegbase<T, U, RoundMode> op(tilingData);
    op.Init(x, scale, groupList, y, amax, yScale, workspace);
    op.template Process<false>();
    SyncAll();
    op.MergeScale();
    op.template Process<true>();
    op.MergeAmax();
    op.EmitYScale();
}

// Scene 1: dynamic per-tensor (no groupList).
template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void RunDynamicTensorKernel(const QuantMaxV2TilingData* tilingData, GM_ADDR x, GM_ADDR scale,
                                              GM_ADDR groupList, GM_ADDR y, GM_ADDR amax, GM_ADDR yScale,
                                              GM_ADDR workspace)
{
    QuantMaxV2DynamicTensorRegbase<T, U, RoundMode> op(tilingData);
    op.Init(x, scale, groupList, y, amax, yScale, workspace);
    op.template Process<false>();
    SyncAll();
    op.MergeScale();
#if QMV2_ARM_EPI_FRONT
    // B1 EPI arm: run the epilogue inside the pass2 seed window (MergeScale
    // has already pre-issued the first pass2 tiles). core0/core1 do the tiny
    // VF + 4B DMA while every core's seed DMA is still in flight.
    op.MergeAmax();
    op.EmitYScale();
    op.template Process<true>();
#elif QMV2_ARM_NO_TAIL
    // B1 de-tail arm: drop the epilogue entirely to measure its share of the
    // wall (drain shadow). amax/y_scale are NOT written in this arm.
    op.template Process<true>();
#else
    op.template Process<true>();
    op.MergeAmax();
    op.EmitYScale();
#endif
}

} // namespace NsQuantMaxV2

#endif // QUANT_MAX_V2_DYNAMIC_KERNEL_H
