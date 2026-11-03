/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software and you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You should refer to the License for details on how to use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GROUPED_QUANT_MAX_V2_DYNAMIC_KERNEL_H
#define GROUPED_QUANT_MAX_V2_DYNAMIC_KERNEL_H

#include "grouped_quant_max_v2_dynamic_group_regbase.h"
#include "grouped_quant_max_v2_dynamic_tensor_regbase.h"

namespace NsGroupedQuantMaxV2 {

// Scene 3: dynamic per-group (groupList, main scene). Two passes with the
// scale merge in between; amax is a mandatory output.
template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void RunDynamicGroupKernel(const GroupedQuantMaxV2TilingData* tilingData, GM_ADDR x, GM_ADDR scale,
                                             GM_ADDR groupList, GM_ADDR y, GM_ADDR amax, GM_ADDR yScale,
                                             GM_ADDR workspace)
{
    GroupedQuantMaxV2DynamicGroupRegbase<T, U, RoundMode> op(tilingData);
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
__aicore__ inline void RunDynamicTensorKernel(const GroupedQuantMaxV2TilingData* tilingData, GM_ADDR x, GM_ADDR scale,
                                              GM_ADDR groupList, GM_ADDR y, GM_ADDR amax, GM_ADDR yScale,
                                              GM_ADDR workspace)
{
    GroupedQuantMaxV2DynamicTensorRegbase<T, U, RoundMode> op(tilingData);
    op.Init(x, scale, groupList, y, amax, yScale, workspace);
    op.template Process<false>();
    SyncAll();
    op.MergeScale();
    op.template Process<true>();
    op.MergeAmax();
    op.EmitYScale();
}

} // namespace NsGroupedQuantMaxV2

#endif // GROUPED_QUANT_MAX_V2_DYNAMIC_KERNEL_H
