/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file l2_normalize_regbase_ara_strided.h
 * \brief L2Normalize ARA strided template (partition B, MODE_ARA_STRIDED) - interface stub.
 *
 * Single R segment that is NOT the tail axis ([A1, R, A0]): R rows are
 * stride-distributed, tiles of [rChunk, alignedCols] are copied in with srcStride
 * spanning A0, and the square sums are column-reduced with
 * ReduceSum<float, Pattern::Reduce::RA>. rChunk parameterizes both forms
 * (rChunk == rSize: full-load; rChunk < rSize: row-split with cross-batch Add
 * merges) - no extra TilingKey. The denominator vector (Maxs(eps) -> Sqrt, RED LINE
 * order) stays in registers and is reused per row (zero-materialization broadcast).
 *
 * Iteration-1 scope (PLAN.md a1_p probe_ara_strided): skeleton only. The compute body
 * is integrated in iteration 2 from probe/probe_ara_strided/.
 */

#ifndef L2_NORMALIZE_REGBASE_ARA_STRIDED_H
#define L2_NORMALIZE_REGBASE_ARA_STRIDED_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "l2_normalize_regbase_common.h"

namespace L2Normalize {
using namespace AscendC;

template <typename T_X>
class AraStrided {
public:
    __aicore__ inline AraStrided() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const L2NormalizeReductionTilingData* tilingData)
    {
        tiling_ = tilingData;
        // Iteration 2: tile buffer init (inQueueX/outQueueY on [rChunk, alignedCols],
        // sqBuf, denBuf, RA tmpBuf) + tile indexing by tilesTotal/blockFactor.
        (void)x;
        (void)y;
    }

    __aicore__ inline void Process()
    {
        // Iteration 2: per-tile rChunk batch loop (CopyIn strided -> sq -> RA reduce ->
        // cross-batch Add merge -> Maxs -> Sqrt -> register-resident denominator ->
        // per-row Div -> Cast -> CopyOut).
        return;
    }

private:
    const L2NormalizeReductionTilingData* tiling_ = nullptr;
};
} // namespace L2Normalize
#endif // L2_NORMALIZE_REGBASE_ARA_STRIDED_H
