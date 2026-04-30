/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 */

/*!
 * \file sync_batch_norm_gather_stats_with_counts_tiling_key.h
 * \brief Tiling key declaration for SyncBatchNormGatherStatsWithCounts
 */

#ifndef SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_TILING_KEY_H_
#define SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_TILING_KEY_H_

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(
    SyncBatchNormGatherStatsWithCounts,
    // 是否group模板: 0 = normal, 1 = group
    ASCENDC_TPL_BOOL_DECL(isGroup, 0, 1),
    // 是否RA场景: 1 = RA(A!=1), 0 = 纯R(A==1)
    ASCENDC_TPL_BOOL_DECL(isRA, 0, 1), );

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_BOOL_SEL(isGroup, 0, 1),
        ASCENDC_TPL_BOOL_SEL(isRA, 0, 1), ), );

#endif  // SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_TILING_KEY_H_
