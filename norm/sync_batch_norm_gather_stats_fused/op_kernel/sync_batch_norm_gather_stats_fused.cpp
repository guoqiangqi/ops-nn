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
#include "sync_batch_norm_gather_stats_fused_common.h"
#include "sync_batch_norm_gather_stats_fused_workspace.h"

using namespace AscendC;

constexpr int64_t KEY_COMMON_FP32 = 101;
constexpr int64_t KEY_COMMON_FP16 = 102;
constexpr int64_t KEY_COMMON_BF16 = 103;
constexpr int64_t KEY_WORKSPACE_FP32 = 201;
constexpr int64_t KEY_WORKSPACE_FP16 = 202;
constexpr int64_t KEY_WORKSPACE_BF16 = 203;

extern "C" __global__ __aicore__ void sync_batch_norm_gather_stats_fused(
    GM_ADDR mean, GM_ADDR invstd, GM_ADDR counts, GM_ADDR runningVar,
    GM_ADDR meanAllOut, GM_ADDR invstdAllOut, GM_ADDR runningVarOut,
    GM_ADDR workspace, GM_ADDR tiling)
{
    GM_ADDR usrWorkspace = GetUserWorkspace(workspace);
    TPipe pipe;
    
    if (TILING_KEY_IS(KEY_COMMON_FP32)) {
        SyncBatchNormGatherStatsFusedCommon<float> op;
        op.Init(mean, invstd, counts, runningVar, meanAllOut, invstdAllOut, runningVarOut, usrWorkspace, tiling, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(KEY_COMMON_FP16)) {
        SyncBatchNormGatherStatsFusedCommon<half> op;
        op.Init(mean, invstd, counts, runningVar, meanAllOut, invstdAllOut, runningVarOut, usrWorkspace, tiling, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(KEY_COMMON_BF16)) {
        SyncBatchNormGatherStatsFusedCommon<bfloat16_t> op;
        op.Init(mean, invstd, counts, runningVar, meanAllOut, invstdAllOut, runningVarOut, usrWorkspace, tiling, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(KEY_WORKSPACE_FP32)) {
        SyncBatchNormGatherStatsFusedWorkspace<float> op;
        op.Init(mean, invstd, counts, runningVar, meanAllOut, invstdAllOut, runningVarOut, usrWorkspace, tiling, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(KEY_WORKSPACE_FP16)) {
        SyncBatchNormGatherStatsFusedWorkspace<half> op;
        op.Init(mean, invstd, counts, runningVar, meanAllOut, invstdAllOut, runningVarOut, usrWorkspace, tiling, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(KEY_WORKSPACE_BF16)) {
        SyncBatchNormGatherStatsFusedWorkspace<bfloat16_t> op;
        op.Init(mean, invstd, counts, runningVar, meanAllOut, invstdAllOut, runningVarOut, usrWorkspace, tiling, &pipe);
        op.Process();
    }
}