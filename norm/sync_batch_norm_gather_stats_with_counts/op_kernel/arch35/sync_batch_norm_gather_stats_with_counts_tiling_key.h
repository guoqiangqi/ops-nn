/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

/*!
 * \file sync_batch_norm_gather_stats_with_counts_tiling_key.h
 * \brief TilingKey definitions for SyncBatchNormGatherStatsWithCounts operator
 */

#ifndef SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_TILING_KEY_H_
#define SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_TILING_KEY_H_

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(
    SyncBatchNormGatherStatsWithCounts,
    ASCENDC_TPL_BOOL_DECL(isGroup, 0, 1),
    ASCENDC_TPL_BOOL_DECL(isRA, 0, 1), );

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_BOOL_SEL(isGroup, 0, 1),
        ASCENDC_TPL_BOOL_SEL(isRA, 0, 1), ), );

#endif // SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_TILING_KEY_H_
