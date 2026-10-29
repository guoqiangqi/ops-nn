/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QUANT_MAX_V2_DYNAMIC_KERNEL_H
#define QUANT_MAX_V2_DYNAMIC_KERNEL_H

#include "quant_max_v2_regbase.h"

namespace QuantMaxV2 {

template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void RunDynamicKernel(const QuantMaxV2TilingData* tilingData, GM_ADDR x, GM_ADDR scale,
                                        GM_ADDR groupList, GM_ADDR y, GM_ADDR amax, GM_ADDR yScale, GM_ADDR workspace)
{
    QuantMaxV2Regbase<T, U, RoundMode> op(tilingData);
    op.Init(x, scale, groupList, y, amax, yScale, workspace);
    // Pass 1: per-group amax only, published to workspace for the cross-core reduction.
    op.template Process<false, true>();
    SyncAll();
    // Each core resolves q for the groups it owns from its own column slice of the amax matrix.
    op.MergeScale();
    // Pass 2: quantize with the merged q.
    op.template Process<true, false, IsSameType<T, bfloat16_t>::value>();
    // amax is a mandatory output; y_scale is emitted alongside it in dynamic mode.
    op.EmitAmaxAndYScale();
}

} // namespace QuantMaxV2

#endif // QUANT_MAX_V2_DYNAMIC_KERNEL_H
