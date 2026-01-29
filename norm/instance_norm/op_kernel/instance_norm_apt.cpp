/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file instance_norm_apt.cpp
 * \brief
 */

#include "kernel_operator.h"
// #include "arch35/instance_norm_common.h"
// #include "arch35/instance_norm_ar_full_reduce.h"

using namespace AscendC;
using namespace InstanceNormOps;

#define TILINGKEY_AR_FULL_REDUCE 200000
// #define TILINGKEY_AR_WELFORD 300000
// #define TILINGKEY_ARA_FULL_REDUCE 400000
// #define TILINGKEY_ARA_WELFORD 500000

// #define DTYPE_X float
// #define DTYPE_WEIGHT float
// #define DTYPE_MEAN float

extern "C" __global__ __aicore__ void instance_norm(
    GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean_out, GM_ADDR variance_out, GM_ADDR workspace, GM_ADDR tiling)
{
    if (g_coreType == AIC) {
        return;
    }

    // KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    if (TILING_KEY_IS(TILINGKEY_AR_FULL_REDUCE)) {
        // GET_TILING_DATA_WITH_STRUCT(InstanceNormARFullReduceTilingData, tiling_data_in, tiling);
        // const InstanceNormARFullReduceTilingData* __restrict tilingData = &tiling_data_in;
        // InstanceNormARFullReduce<DTYPE_X, DTYPE_WEIGHT, DTYPE_MEAN> op(tilingData);
        // op.Init(x, gamma, beta, y, mean_out, variance_out);
        // op.Process();
    } 
    // else if (TILING_KEY_IS(TILINGKEY_AR_WELFORD)) {
    //     GET_TILING_DATA_WITH_STRUCT(InstanceNormARSplitRTilingData, tiling_data_in, tiling);
    //     const InstanceNormARSplitRTilingData* __restrict tilingData = &tiling_data_in;
    //     InstanceNormARWelford<DTYPE_X, DTYPE_WEIGHT, DTYPE_RUNNING_MEAN> op(tilingData);
    //     op.Init(x, gamma, beta, y, mean_out, variance_out);
    //     op.Process();
    // } else if (TILING_KEY_IS(TILINGKEY_ARA_FULL_REDUCE)) {
    //     GET_TILING_DATA_WITH_STRUCT(InstanceNormARAFullReduceTilingData, tiling_data_in, tiling);
    //     const InstanceNormARAFullReduceTilingData* __restrict tilingData = &tiling_data_in;
    //     InstanceNormARAFullReduce<DTYPE_X, DTYPE_WEIGHT, DTYPE_RUNNING_MEAN> op(tilingData);
    //     op.Init(x, gamma, beta, y, mean_out, variance_out);
    //     op.Process();
    // } else if (TILING_KEY_IS(TILINGKEY_ARA_WELFORD)) {
    //     GET_TILING_DATA_WITH_STRUCT(InstanceNormARAWelfordTilingData, tiling_data_in, tiling);
    //     const InstanceNormARAWelfordTilingData* __restrict tilingData = &tiling_data_in;
    //     InstanceNormARAWelford<DTYPE_X, DTYPE_WEIGHT, DTYPE_RUNNING_MEAN> op(tilingData);
    //     op.Init(x, gamma, beta, y, mean_out, variance_out);
    //     op.Process();
    // }
}
