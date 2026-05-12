/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */

/*!
 * \file sync_batch_norm_gather_stats_with_counts_apt.cpp
 * \brief SyncBatchNormGatherStatsWithCounts kernel entry — tiling key + dtype dispatch
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch35/sync_batch_norm_gather_stats_with_counts_normal.h"
#include "arch35/sync_batch_norm_gather_stats_with_counts_tiling_key.h"

using namespace AscendC;

template <bool isGroup, bool isRA>
__global__ __aicore__ void sync_batch_norm_gather_stats_with_counts(
    GM_ADDR mean_all, GM_ADDR inv_std_all, GM_ADDR count_all, GM_ADDR mean_bc,
    GM_ADDR count_sum, GM_ADDR running_var,
    GM_ADDR invert_std, GM_ADDR running_var_update,
    GM_ADDR workspace, GM_ADDR tiling)
{
    // normal template: isGroup == 0
    if constexpr (!isGroup) {
        REGISTER_TILING_DEFAULT(SyncBatchNormGatherStatsWithCountsTilingDataNormal);
        GET_TILING_DATA_WITH_STRUCT(SyncBatchNormGatherStatsWithCountsTilingDataNormal, tilingData, tiling);

        SyncBatchNormGatherStatsWithCountsNormal<DTYPE_MEAN_ALL> op;
        op.Init(mean_all, inv_std_all, count_all, mean_bc,
                count_sum, running_var, invert_std, running_var_update,
                &tilingData);
        op.Process();
    }
}
