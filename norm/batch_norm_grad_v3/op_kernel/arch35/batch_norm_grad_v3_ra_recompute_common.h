/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef BATCH_NORM_GRAD_V3_RA_RECOMPUTE_COMMON_H
#define BATCH_NORM_GRAD_V3_RA_RECOMPUTE_COMMON_H

#include "batch_norm_grad_v3_common.h"

namespace BatchNormGradV3 {
__aicore__ inline int64_t RecomputeHotBlock(int64_t rLength, int64_t statsFactor, int64_t statsBlocks,
                                            int64_t foldPoint, int64_t dxFactor)
{
    // A single DX tile needs no permutation or scalar division.
    if (rLength <= dxFactor) {
        return 0;
    }
    int64_t recentEnd = rLength;
    if (foldPoint > 0 && statsBlocks < TWO * foldPoint) {
        recentEnd = foldPoint * statsFactor;
        recentEnd = recentEnd < rLength ? recentEnd : rLength;
    }
    return (recentEnd - 1) / dxFactor;
}

__aicore__ inline int64_t RecomputeBlockIndex(int64_t iteration, int64_t blocks, int64_t hot)
{
    return iteration <= hot ? hot - iteration : blocks - 1 - (iteration - hot - 1);
}
} // namespace BatchNormGradV3
#endif
