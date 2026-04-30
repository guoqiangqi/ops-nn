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
 * \file sync_batch_norm_gather_stats_with_counts_tiling_data.h
 * \brief tiling data struct for SyncBatchNormGatherStatsWithCounts
 */

#ifndef SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_TILING_DATA_H_
#define SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_TILING_DATA_H_

// Normal模板的TilingData
struct SyncBatchNormGatherStatsWithCountsTilingDataNormal {
    int64_t r;
    int64_t a;
    int64_t rUbFactor;       // R轴ub切分因子
    int64_t aUbFactor;       // A轴ub切分因子
    int64_t aUbFactorAlign;  // aUbFactor 对齐到blocksize(32B)
    int64_t aBlkFactor;      // A轴多核切分因子
    float momentum;          // momentum attr
    float epsilon;           // epsilon attr
};

// Group模板的TilingData
struct SyncBatchNormGatherStatsWithCountsTilingDataGroup {
    int64_t r;
    int64_t a;
    int64_t rUbFactor;       // R轴ub切分因子
    int64_t aUbFactor;       // A轴ub切分因子, group模板下也是A轴的多核切分因子
    int64_t aUbFactorAlign;  // aUbFactor 对齐到blocksize(32B)
    int64_t rBlkCnt;         // R轴用来开多核的个数
    int64_t rBlkFactor;      // R轴多核切分因子
    float momentum;          // momentum attr
    float epsilon;           // epsilon attr
};

#endif  // SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_TILING_DATA_H_
