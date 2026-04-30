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
#include "sync_batch_norm_gather_stats_fused_tiling_data.h"
#include "arch35/sync_batch_norm_gather_stats_fused_impl.h"

using namespace SyncBatchNormGatherStatsFused;
using namespace AscendC;

extern "C" __global__ aicore void sync_batch_norm_gather_stats_fused(
    GM_ADDR mean, GM_ADDR invstd, GM_ADDR counts, GM_ADDR runningMean, GM_ADDR runningVar,
    GM_ADDR meanAllOut, GM_ADDR invstdAllOut, GM_ADDR runningVarOut,
    GM_ADDR tilingDataGM, GM_ADDR workspace)
{
    GET_TILING_DATA(tilingData, tilingDataGM);
    const SyncBatchNormGatherStatsFusedTilingData* td = 
        reinterpret_cast<const SyncBatchNormGatherStatsFusedTilingData*>(tilingData);
    
    TPipe pipe;
    
    if (td->isFP16) {
        SyncBatchNormGatherStatsFusedImpl<half> op;
        op.Init(mean, invstd, counts, runningMean, runningVar,
                meanAllOut, invstdAllOut, runningVarOut, td, &pipe);
        op.Process();
    } else if (td->isBF16) {
        SyncBatchNormGatherStatsFusedImpl<bfloat16> op;
        op.Init(mean, invstd, counts, runningMean, runningVar,
                meanAllOut, invstdAllOut, runningVarOut, td, &pipe);
        op.Process();
    } else {
        SyncBatchNormGatherStatsFusedImpl<float> op;
        op.Init(mean, invstd, counts, runningMean, runningVar,
                meanAllOut, invstdAllOut, runningVarOut, td, &pipe);
        op.Process();
    }
}