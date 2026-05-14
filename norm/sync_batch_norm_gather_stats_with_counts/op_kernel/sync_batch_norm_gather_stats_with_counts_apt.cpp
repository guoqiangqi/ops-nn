/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch35/sync_batch_norm_gather_stats_with_counts_normal.h"
#include "arch35/sync_batch_norm_gather_stats_with_counts_group.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void sync_batch_norm_gather_stats_with_counts(
    GM_ADDR mean_all, GM_ADDR inv_std_all, GM_ADDR count_all, GM_ADDR mean_bc,
    GM_ADDR count_sum, GM_ADDR running_var,
    GM_ADDR invert_std, GM_ADDR running_var_update,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SyncBatchNormGatherStatsWithCountsTilingData);
    GET_TILING_DATA_WITH_STRUCT(
        SyncBatchNormGatherStatsWithCountsTilingData, tilingData, tiling);

    if (TILING_KEY_IS(0)) {
        SyncBatchNormGatherStatsWithCountsNormal<DTYPE_MEAN_ALL, false> op;
        op.Init(mean_all, inv_std_all, count_all, mean_bc,
                count_sum, running_var, invert_std, running_var_update,
                &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(1)) {
        SyncBatchNormGatherStatsWithCountsNormal<DTYPE_MEAN_ALL, true> op;
        op.Init(mean_all, inv_std_all, count_all, mean_bc,
                count_sum, running_var, invert_std, running_var_update,
                &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(2)) {
        SyncBatchNormGatherStatsWithCountsGroup<DTYPE_MEAN_ALL, false> op;
        op.Init(mean_all, inv_std_all, count_all, mean_bc,
                count_sum, running_var, invert_std, running_var_update,
                workspace, &tilingData);
        op.Process();
    } else {
        SyncBatchNormGatherStatsWithCountsGroup<DTYPE_MEAN_ALL, true> op;
        op.Init(mean_all, inv_std_all, count_all, mean_bc,
                count_sum, running_var, invert_std, running_var_update,
                workspace, &tilingData);
        op.Process();
    }
}
