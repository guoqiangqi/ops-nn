/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software and you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You should refer to the License for details on how to use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GROUPED_QUANT_MAX_V2_STATIC_KERNEL_H
#define GROUPED_QUANT_MAX_V2_STATIC_KERNEL_H

#include "grouped_quant_max_v2_static_group_regbase.h"
#include "grouped_quant_max_v2_static_tensor_regbase.h"

namespace NsGroupedQuantMaxV2 {

// Scene 4: static per-group (xScale + groupList). amax is a mandatory output:
// always reduce and emit it. The hierarchical path (N-1) performs its own
// second SyncAll inside MergeAmax.
template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void RunStaticGroupKernel(const GroupedQuantMaxV2TilingData* tilingData, GM_ADDR x, GM_ADDR scale,
                                            GM_ADDR groupList, GM_ADDR y, GM_ADDR amax, GM_ADDR yScale,
                                            GM_ADDR workspace)
{
    GroupedQuantMaxV2StaticGroupRegbase<T, U, RoundMode> op(tilingData);
    op.Init(x, scale, groupList, y, amax, yScale, workspace);
    op.Process();
    SyncAll();
    op.MergeAmax();
}

// Scene 2: static per-tensor (xScale, no groupList).
template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void RunStaticTensorKernel(const GroupedQuantMaxV2TilingData* tilingData, GM_ADDR x, GM_ADDR scale,
                                             GM_ADDR groupList, GM_ADDR y, GM_ADDR amax, GM_ADDR yScale,
                                             GM_ADDR workspace)
{
    GroupedQuantMaxV2StaticTensorRegbase<T, U, RoundMode> op(tilingData);
    op.Init(x, scale, groupList, y, amax, yScale, workspace);
    op.Process();
    SyncAll();
    op.MergeAmax();
}

} // namespace NsGroupedQuantMaxV2

#endif // GROUPED_QUANT_MAX_V2_STATIC_KERNEL_H
