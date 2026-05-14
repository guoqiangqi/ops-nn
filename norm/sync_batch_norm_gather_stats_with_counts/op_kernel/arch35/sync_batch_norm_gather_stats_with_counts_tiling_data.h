/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

/*!
 * \file sync_batch_norm_gather_stats_with_counts_tiling_data.h
 * \brief Unified TilingData structure for SyncBatchNormGatherStatsWithCounts operator
 *
 * Note: Uses a single struct (not separate Normal/Group structs) because the
 * kernel compiler only allows one REGISTER_TILING_DEFAULT registration.
 */

#ifndef SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_TILING_DATA_H_
#define SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_TILING_DATA_H_

struct SyncBatchNormGatherStatsWithCountsTilingData {
    int64_t r;
    int64_t a;
    int64_t rUbFactor;
    int64_t aUbFactor;
    int64_t aUbFactorAlign;
    int64_t aBlkFactor;    // used by Normal template
    int64_t rBlkCnt;        // used by Group template
    int64_t rBlkFactor;     // used by Group template
    int64_t preReduceUbSize;
    int64_t postReduceUbSize;
    int64_t tmpBufUbSize;
    int64_t cacheBufUbSize;
    float momentum;
    float epsilon;
};

#endif // SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_TILING_DATA_H_
