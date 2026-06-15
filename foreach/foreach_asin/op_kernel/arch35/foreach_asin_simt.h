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
 * \file foreach_asin_simt.h
 * \brief SIMT kernel implementation for foreach_asin
 */

#ifndef FOREACH_ASIN_SIMT_H
#define FOREACH_ASIN_SIMT_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "foreach_asin_tiling_data.h"
#include "foreach_asin_tiling_key.h"
#include "simt_api/math_functions.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/asc_bf16.h"
#include "simt_api/asc_simt.h"

namespace NsForeachAsin {
using namespace AscendC;

constexpr uint32_t THREAD_NUM_INT32 = 1024;
constexpr uint32_t THREAD_NUM_INT64 = 512;

template <typename IDX_T>
constexpr uint32_t THREAD_NUM_VF = (sizeof(IDX_T) == 4) ? THREAD_NUM_INT32 : THREAD_NUM_INT64;

template <typename T>
__simt_callee__ inline T ComputeAsin(T val)
{
    if constexpr (std::is_same<T, float>::value) {
        return asinf(val);
    } else if constexpr (std::is_same<T, half>::value) {
        float fVal = __half2float(val);
        float result = asinf(fVal);
        return __float2half_rn(result);
    } else {
        float fVal = __bfloat162float(val);
        float result = asinf(fVal);
        return __float2bfloat16_rn(result);
    }
}

template <typename T, typename IDX_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM_VF<IDX_T>) inline void ForeachAsinSimtKernel(
    IDX_T localStart, IDX_T localEnd, __gm__ T* xAddr, __gm__ T* yAddr)
{
    for (int64_t i = static_cast<int64_t>(localStart) + static_cast<int64_t>(threadIdx.x); i < static_cast<int64_t>(localEnd);
         i += static_cast<int64_t>(blockDim.x)) {
        T val = xAddr[i];
        yAddr[i] = ComputeAsin<T>(val);
    }
}

template <typename T>
__aicore__ inline void Process(GM_ADDR x, GM_ADDR y, const ForeachAsinTilingData* tilingData)
{
    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    int64_t coreStart = blockIdx * tilingData->perCoreElements;
    int64_t coreEnd = coreStart + tilingData->perCoreElements;

    if (coreEnd > tilingData->totalElements) {
        coreEnd = tilingData->totalElements;
    }
    if (coreStart >= tilingData->totalElements) {
        return;
    }

    ListTensorDesc xList(reinterpret_cast<__gm__ void*>(x));
    ListTensorDesc yList(reinterpret_cast<__gm__ void*>(y));

    for (int32_t t = 0; t < tilingData->tensorNum; t++) {
        int64_t tensorStart = tilingData->tensorCumulativeOffset[t];
        int64_t tensorEnd = tilingData->tensorCumulativeOffset[t + 1];

        int64_t segStart = (coreStart > tensorStart) ? coreStart : tensorStart;
        int64_t segEnd = (coreEnd < tensorEnd) ? coreEnd : tensorEnd;

        if (segStart >= segEnd) {
            continue;
        }

        int64_t localStart = segStart - tensorStart;
        int64_t localEnd = segEnd - tensorStart;

        __gm__ T* xAddr = xList.GetDataPtr<T>(t);
        __gm__ T* yAddr = yList.GetDataPtr<T>(t);

        if (localEnd <= static_cast<int64_t>(INT32_MAX)) {
            using IDX_T = int32_t;
            asc_vf_call<ForeachAsinSimtKernel<T, IDX_T>>(
                dim3(THREAD_NUM_VF<IDX_T>), static_cast<IDX_T>(localStart), static_cast<IDX_T>(localEnd), xAddr,
                yAddr);
        } else {
            using IDX_T = int64_t;
            asc_vf_call<ForeachAsinSimtKernel<T, IDX_T>>(
                dim3(THREAD_NUM_VF<IDX_T>), localStart, localEnd, xAddr, yAddr);
        }
    }
}

} // namespace NsForeachAsin

#endif // FOREACH_ASIN_SIMT_H
