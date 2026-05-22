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
 * \file sync_batch_norm_gather_stats_with_counts_tiling_data.h
 * \brief TilingData 结构体（arch35）
 *
 * 字段定义见 sync_batch_norm_design.md §五。
 *  - ARA pattern (C ≥ 2, isTailR=0)：axisNum=3, axisShape=[1,K,C], aSplit=2, rSplit=1
 *  - AR pattern  (C = 1, isTailR=1)：axisNum=2, axisShape=[1,K,1], aSplit=0, rSplit=1
 */

#ifndef SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_TILING_DATA_H
#define SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_TILING_DATA_H

#include <cstdint>

struct SyncBatchNormGatherStatsWithCountsTilingData {
    // ─── pattern 描述（去 1 / 合 / 补 1 之后）───
    int32_t axisNum = 0;             // 3 → ARA (isTailR=0)；2 → AR (isTailR=1)
    int64_t axisShape[3] = {0, 0, 0};  // ARA: [1,K,C]；AR: [1,K,1]
    int64_t axisStride[3] = {0, 0, 0}; // ARA: [K*C,C,1]；AR: [K,1,0]

    // ─── 多核切分 ───
    int32_t aBlkSplitAxisIdx = 0;    // ARA: 2 (C)；AR: 0
    int32_t usedCoreNum = 0;
    int64_t aBlkFactor = 0;

    // ─── UB 切分 ───
    int32_t aSplitAxisIdx = 0;       // ARA: 2；AR: 0
    int32_t rSplitAxisIdx = 0;       // 恒为 1（K 轴）
    int64_t aUbFactor = 0;
    int64_t aUbFactorAlign = 0;
    int64_t rUbFactor = 0;
    int64_t innerAProd = 1;          // 本算子恒 1
    int64_t innerAProdAlign = 1;     // 本算子恒 1
    int64_t innerRProd = 1;          // 本算子恒 1
    int64_t innerRProdAlign = 1;     // 本算子恒 1

    // ─── 外层 R loop 扁平化（二分用）───
    int64_t rLoopCntTotal = 0;       // = CeilDiv(K, rUbFactor)

    // ─── UB buffer 字节数（详见 §九）───
    int64_t preReduceUbSize = 0;     // 单路 preIn 大小
    int64_t postReduceUbSize = 0;    // 单路 post / outBuf 大小
    int64_t tmpBufUbSize = 0;        // 单份 tmpBuf 大小（共 2 份）
    int64_t cacheBufUbSize = 0;      // 16KB

    // ─── attr ───
    float epsilon = 0.0f;
    float momentum = 0.0f;
};

#endif  // SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_TILING_DATA_H
