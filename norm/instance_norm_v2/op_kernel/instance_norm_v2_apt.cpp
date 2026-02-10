/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file instance_norm_v2_apt.cpp
 * \brief InstanceNorm V2 kernel pattern registration
 */

#include "kernel_operator.h"
#include "arch35/instance_norm_v2_ar_small_r.h"
#include "arch35/instance_norm_v2_ar_full_load.h"
#include "arch35/instance_norm_v2_ara_full_load.h"
#include "arch35/instance_norm_v2_ara_small_r.h"

using namespace AscendC;
using namespace InstanceNormV2Ops;

namespace
{
#define TILINGKEY_AR_SMALL_R 500
#define TILINGKEY_AR 1000
#define TILINGKEY_ARA 10000
#define TILINGKEY_ARA_SMALL_R 15000

}  // namespace

#define INSTANCE_NORM_V2_AR_SMALL_R_IMPL(INPUT_TYPE, OUTPUT_TYPE, GAMMA_TYPE)                \
    do {                                                                                     \
        GET_TILING_DATA_WITH_STRUCT(InstanceNormV2ARSmallRTilingData, tilingDataIn, tiling); \
        const InstanceNormV2ARSmallRTilingData* __restrict tilingData = &tilingDataIn;       \
        TPipe pipe;                                                                          \
        InstanceNormV2ARSmallR<INPUT_TYPE, GAMMA_TYPE> op(pipe);                            \
        op.Init(x, gamma, beta, y, mean, var, tilingData);                                  \
        op.Process();                                                                       \
    } while (0)

#define INSTANCE_NORM_V2_AR_IMPL(INPUT_TYPE, OUTPUT_TYPE, GAMMA_TYPE)                \
    do {                                                                              \
        GET_TILING_DATA_WITH_STRUCT(InstanceNormV2ARTilingData, tilingDataIn, tiling);\
        const InstanceNormV2ARTilingData* __restrict tilingData = &tilingDataIn;    \
        TPipe pipe;                                                                   \
        InstanceNormV2ARFullLoad<INPUT_TYPE, GAMMA_TYPE> op(&pipe);                  \
        op.Init(x, gamma, beta, y, mean, var, &pipe);                                \
        op.Process();                                                                 \
    } while (0)

#define INSTANCE_NORM_V2_ARA_IMPL(INPUT_TYPE, OUTPUT_TYPE, GAMMA_TYPE)                \
    do {                                                                               \
        GET_TILING_DATA_WITH_STRUCT(InstanceNormV2ARATilingData, tiling_data_in, tiling);\
        const InstanceNormV2ARATilingData* __restrict tilingData = &tiling_data_in;  \
        TPipe pipe;                                                                    \
        InstanceNormV2ARAFullLoad<INPUT_TYPE, GAMMA_TYPE> op(tilingData);             \
        op.Init(x, gamma, beta, y, mean, var, &pipe);                                 \
        op.Process();                                                                  \
    } while (0)

#define INSTANCE_NORM_V2_ARA_SMALL_R_IMPL(INPUT_TYPE, OUTPUT_TYPE, GAMMA_TYPE)                \
    do {                                                                                      \
        GET_TILING_DATA_WITH_STRUCT(InstanceNormV2ARASmallRTilingData, tiling_data_in, tiling);\
        const InstanceNormV2ARASmallRTilingData* __restrict tilingData = &tiling_data_in;    \
        TPipe pipe;                                                                           \
        InstanceNormV2ARASmallR<INPUT_TYPE, GAMMA_TYPE> op(tilingData);                      \
        op.Init(x, gamma, beta, y, mean, var, &pipe);                                        \
        op.Process();                                                                         \
    } while (0)

extern "C" __global__ __aicore__ void instance_norm_v2(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                                           GM_ADDR mean, GM_ADDR var, GM_ADDR workspace,
                                                           GM_ADDR tiling)
{
    if (g_coreType == AIC) {
        return;
    }
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (TILING_KEY_IS(TILINGKEY_AR_SMALL_R)) {
        INSTANCE_NORM_V2_AR_SMALL_R_IMPL(DTYPE_X, DTYPE_Y, DTYPE_GAMMA);
    } else if (TILING_KEY_IS(TILINGKEY_AR)) {
        INSTANCE_NORM_V2_AR_IMPL(DTYPE_X, DTYPE_Y, DTYPE_GAMMA);
    } else if (TILING_KEY_IS(TILINGKEY_ARA)) {
        INSTANCE_NORM_V2_ARA_IMPL(DTYPE_X, DTYPE_Y, DTYPE_GAMMA);
    } else if (TILING_KEY_IS(TILINGKEY_ARA_SMALL_R)) {
        INSTANCE_NORM_V2_ARA_SMALL_R_IMPL(DTYPE_X, DTYPE_Y, DTYPE_GAMMA);
    }
}