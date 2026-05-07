/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "arch35/sync_batch_norm_gather_stats_fused_impl.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace SyncBatchNormGatherStatsFused;
using namespace AscendC;

#define SYNC_BATCH_NORM_GATHER_STATS_FUSED_FP32 1
#define SYNC_BATCH_NORM_GATHER_STATS_FUSED_FP16 2
#define SYNC_BATCH_NORM_GATHER_STATS_FUSED_BF16 3

extern "C" __global__ __aicore__ void sync_batch_norm_gather_stats_fused(
    GM_ADDR mean, GM_ADDR invstd, GM_ADDR counts, GM_ADDR runningMean, GM_ADDR runningVar,
    GM_ADDR meanAllOut, GM_ADDR invstdAllOut, GM_ADDR runningVarOut,
    GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(SyncBatchNormGatherStatsFusedTilingData, tiling_data_in, tiling);
    const SyncBatchNormGatherStatsFusedTilingData* __restrict tilingData = &tiling_data_in;
    
    TPipe pipe;
    
    if (TILING_KEY_IS(SYNC_BATCH_NORM_GATHER_STATS_FUSED_FP16)) {
        SyncBatchNormGatherStatsFusedImpl<half> op(tilingData, &pipe);
        op.Init(mean, invstd, counts, runningMean, runningVar,
                meanAllOut, invstdAllOut, runningVarOut);
        op.Process();
    } else if (TILING_KEY_IS(SYNC_BATCH_NORM_GATHER_STATS_FUSED_BF16)) {
        SyncBatchNormGatherStatsFusedImpl<bfloat16> op(tilingData, &pipe);
        op.Init(mean, invstd, counts, runningMean, runningVar,
                meanAllOut, invstdAllOut, runningVarOut);
        op.Process();
    } else {
        SyncBatchNormGatherStatsFusedImpl<float> op(tilingData, &pipe);
        op.Init(mean, invstd, counts, runningMean, runningVar,
                meanAllOut, invstdAllOut, runningVarOut);
        op.Process();
    }
}