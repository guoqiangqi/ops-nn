/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file wqbmm_cmct_coord.h
 * \brief wqbmmv2 自研 cmct 风格组件的 GM offset 计算（仅 ND 格式、batchA==batchB==batchC）。
 *        逻辑对标 matmul/common/cmct/utils/coord_utils.h 的 GetOffsetForNDLayout，
 *        砍掉非连续 ND（sliceM/srcNdStride）与 splitK 分支（本路径不存在）。
 */
#pragma once

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "wqbmm_cmct_utils.h"

namespace WeightQuantBatchMatmulV2::Arch35::WqbmmCmct {

// blockCoord: {mOffset, nOffset, kOffset(固定为0), batchIdx}
// 返回: {offsetA, offsetB, offsetC, offsetBias}，per-channel scale 的 GM 偏移与 offsetBias 相同（均按 N 索引）
template <class BlockCoord, class ProblemShape>
__aicore__ inline AscendC::Coord<int64_t, int64_t, int64_t, int64_t> GetOffsetNd(BlockCoord blockCoord,
                                                                                 ProblemShape problemShape,
                                                                                 bool transA, bool transB, bool isBias)
{
    int64_t m = Get<MNK_M>(problemShape);
    int64_t n = Get<MNK_N>(problemShape);
    int64_t k = Get<MNK_K>(problemShape);
    int64_t mOffset = Get<MNK_M>(blockCoord);
    int64_t nOffset = Get<MNK_N>(blockCoord);
    int64_t batchIdx = Get<MNK_B>(blockCoord);

    int64_t offsetA = batchIdx * m * k;
    int64_t offsetB = batchIdx * n * k;
    int64_t offsetC = batchIdx * m * n + mOffset * n + nOffset;
    int64_t offsetBias = 0;
    if (transA) {
        offsetA += mOffset;
    } else {
        offsetA += mOffset * k;
    }
    if (transB) {
        offsetB += nOffset * k;
    } else {
        offsetB += nOffset;
    }
    if (isBias) {
        offsetBias = nOffset;
    }
    return {offsetA, offsetB, offsetC, offsetBias};
}

} // namespace WeightQuantBatchMatmulV2::Arch35::WqbmmCmct
