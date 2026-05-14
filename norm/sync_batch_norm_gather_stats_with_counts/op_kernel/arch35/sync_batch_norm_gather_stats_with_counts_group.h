/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

/*!
 * \file sync_batch_norm_gather_stats_with_counts_group.h
 * \brief Group template kernel for SyncBatchNormGatherStatsWithCounts
 *
 * Multi-core split on both R-axis and A-axis.
 * Cores process partial R-axis blocks, reduce to workspace, then
 * do a second reduce pass across workspace results.
 * NOT YET IMPLEMENTED per design doc section 4.3.
 */

#ifndef SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_GROUP_H_
#define SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_GROUP_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sync_batch_norm_gather_stats_with_counts_tiling_data.h"

using namespace AscendC;

template <typename D_T, bool isRA>
class SyncBatchNormGatherStatsWithCountsGroup {
public:
    using ComputeT = float;
    using TilingData = SyncBatchNormGatherStatsWithCountsTilingData;

    __aicore__ inline SyncBatchNormGatherStatsWithCountsGroup() {}

    __aicore__ inline void Init(
        GM_ADDR meanAll, GM_ADDR invStdAll, GM_ADDR countAll, GM_ADDR meanBc,
        GM_ADDR countSum, GM_ADDR runningVar,
        GM_ADDR invertStd, GM_ADDR runningVarUpdate,
        GM_ADDR workspace, const TilingData* td)
    {
        // TODO: Group template not yet implemented
        // See design doc section 2.3.2 for data flow and section 4.3
    }

    __aicore__ inline void Process()
    {
        // TODO: Group template not yet implemented
    }
};

#endif // SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_GROUP_H_
