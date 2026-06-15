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
 * \file foreach_round_off_number_simt.h
 * \brief SIMT kernel implementation for foreach_round_off_number operator.
 *        Computes element-wise round (half to even) on a tensor list.
 */

#ifndef FOREACH_ROUND_OFF_NUMBER_SIMT_H
#define FOREACH_ROUND_OFF_NUMBER_SIMT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/asc_simt.h"
#include "simt_api/math_functions.h"
#include "simt_api/device_functions.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/asc_bf16.h"
#include "foreach_round_off_number_tiling_data.h"
#include "foreach_round_off_number_tiling_key.h"

namespace NsForeachRoundOffNumber {

using namespace AscendC;

constexpr uint32_t THREAD_NUM_INT32 = 1024;
constexpr uint32_t THREAD_NUM_INT64 = 512;

template <typename IDX_T>
constexpr uint32_t THREAD_NUM_VF = (sizeof(IDX_T) == 4) ? THREAD_NUM_INT32 : THREAD_NUM_INT64;

template <typename T>
__simt_callee__ inline __gm__ T* SimtGetTensorAddr(GM_ADDR tensorListPtr, int64_t idx)
{
    __gm__ uint64_t* dataAddr = reinterpret_cast<__gm__ uint64_t*>(tensorListPtr);
    uint64_t tensorPtrOffset = *dataAddr;
    constexpr uint32_t PTR_OFFSET_SHIFT = 3;
    __gm__ uint64_t* tensorPtr = dataAddr + (tensorPtrOffset >> PTR_OFFSET_SHIFT);
    return reinterpret_cast<__gm__ T*>(*(tensorPtr + idx));
}

template <typename T, typename IDX_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM_VF<IDX_T>) inline void OpForeachRoundOffNumberSimt(
    int32_t tensorCount, __gm__ const int64_t* tensorElements, GM_ADDR xList, GM_ADDR yList,
    __gm__ const int8_t* roundMode)
{
    for (int32_t t = 0; t < tensorCount; t++) {
        int64_t count = tensorElements[t];
        if (count == 0) {
            continue;
        }

        __gm__ T* xData = SimtGetTensorAddr<T>(xList, t);
        __gm__ T* yData = SimtGetTensorAddr<T>(yList, t);

        IDX_T tid = static_cast<IDX_T>(
            blockIdx.x * blockDim.x + threadIdx.x);
        IDX_T stride = static_cast<IDX_T>(blockDim.x * gridDim.x);

        for (IDX_T idx = tid; idx < static_cast<IDX_T>(count); idx += stride) {
            T xVal = xData[idx];
            if constexpr (std::is_same_v<T, float>) {
                yData[idx] = rintf(xVal);
            } else if constexpr (std::is_same_v<T, half>) {
                yData[idx] = hrint(xVal);
            } else {
                float fVal = __bfloat162float(xVal);
                yData[idx] = __float2bfloat16_rn(rintf(fVal));
            }
        }
    }
}

template <typename T>
__aicore__ inline void Process(GM_ADDR x, GM_ADDR roundMode, GM_ADDR y, GM_ADDR tiling)
{
    __gm__ const ForeachRoundOffNumberTilingData* tilingGm =
        reinterpret_cast<__gm__ const ForeachRoundOffNumberTilingData*>(tiling);

    __gm__ const int64_t* elemCounts = tilingGm->tensorElements;
    int32_t tensorCount = tilingGm->tensorCount;

    int64_t totalElements = tilingGm->totalElements;
    if (totalElements <= static_cast<int64_t>(INT32_MAX)) {
        using IDX_T = int32_t;
        asc_vf_call<OpForeachRoundOffNumberSimt<T, IDX_T>>(
            dim3(THREAD_NUM_VF<IDX_T>), tensorCount, elemCounts, x, y,
            reinterpret_cast<__gm__ const int8_t*>(roundMode));
    } else {
        using IDX_T = int64_t;
        asc_vf_call<OpForeachRoundOffNumberSimt<T, IDX_T>>(
            dim3(THREAD_NUM_VF<IDX_T>), tensorCount, elemCounts, x, y,
            reinterpret_cast<__gm__ const int8_t*>(roundMode));
    }
}

} // namespace NsForeachRoundOffNumber

#endif // FOREACH_ROUND_OFF_NUMBER_SIMT_H
