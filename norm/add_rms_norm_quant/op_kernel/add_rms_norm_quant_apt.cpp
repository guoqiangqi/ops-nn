/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file add_rms_norm_quant_apt.cpp
 * \brief
 */
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310 || (defined(__NPU_ARCH__) && __NPU_ARCH__ == 5102)
#include "arch35/add_rms_norm_quant_regbase.h"
#include "arch35/add_rms_norm_quant_regbase_perf.h"
#include "arch35/add_rms_norm_quant_regbase_split_reduce.h"
#else
#include "add_rms_norm_quant.h"
#include "add_rms_norm_quant_split_d.h"
#include "add_rms_norm_quant_single_n.h"
#endif

#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310 || (defined(__NPU_ARCH__) && __NPU_ARCH__ == 5102)
using namespace AddRmsNormQuant;
#endif
using namespace AscendC;

#ifndef DTYPE_ZERO_POINTS2
#define DTYPE_ZERO_POINTS2 float
#endif

#ifndef DTYPE_ZERO_POINTS1
#define DTYPE_ZERO_POINTS1 DTYPE_ZERO_POINTS2
#endif

#define INIT_AND_PROCESS                                                                             \
    do {                                                                                             \
        op.Init(x1, x2, gamma, scales1, scales2, zero_points1, zero_points2, beta, y1, y2, x, nullptr, tilingData); \
        op.Process();                                                                                \
    } while (0)

extern "C" __global__ __aicore__ void add_rms_norm_quant(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR scales1, GM_ADDR scales2, GM_ADDR zero_points1, GM_ADDR zero_points2,
    GM_ADDR beta, GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR workspace, GM_ADDR tiling)
{
    TPipe pipe;
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310 || (defined(__NPU_ARCH__) && __NPU_ARCH__ == 5102)
    GET_TILING_DATA_WITH_STRUCT(AddRmsNormQuantRegbaseTilingData, tilingDataIn, tiling);
    const AddRmsNormQuantRegbaseTilingData* __restrict tilingData = &tilingDataIn;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    // Tiling key encoding: [thousands]=hasResOut, [hundreds]=hasBeta, [tens]=quant combo, [ones]=kernelType.
    // kernelType: 0=Normal, 1=SplitReduce, 2=Perf. Use modulo to dispatch.
    switch (TILING_KEY_VAR % 10) {
        case 0: {
            KernelAddRmsNormQuantRegbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, AddRmsNormQuantRegbaseTilingData> op(&pipe);
            INIT_AND_PROCESS;
            break;
        }
        case 1: {
            KernelAddRmsNormQuantRegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, AddRmsNormQuantRegbaseTilingData> op(&pipe);
            INIT_AND_PROCESS;
            break;
        }
        case 2: {
            KernelAddRmsNormQuantRegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, AddRmsNormQuantRegbaseTilingData> op(&pipe);
            INIT_AND_PROCESS;
            break;
        }
        default:
            break;
    }
#else
    GET_TILING_DATA_WITH_STRUCT(AddRMSNormQuantTilingData, tilingDataIn, tiling);
    const AddRMSNormQuantTilingData* __restrict tilingData = &tilingDataIn;
    if (TILING_KEY_IS(0)) {
        KernelAddRmsNormQuant<DTYPE_X1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1> op(&pipe);
        INIT_AND_PROCESS;
    } else if (TILING_KEY_IS(1)) {
        KernelAddRmsNormQuantSplitD<DTYPE_X1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1> op(&pipe);
        INIT_AND_PROCESS;
    } else if (TILING_KEY_IS(3)) {
        KernelAddRmsNormQuantSingleN<DTYPE_X1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1> op(&pipe);
        INIT_AND_PROCESS;
    }
#endif
}
