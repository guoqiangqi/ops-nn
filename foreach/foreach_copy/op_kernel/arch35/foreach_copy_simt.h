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
 * \file foreach_copy_simt.h
 * \brief SIMT kernel implementation for foreach_copy operator.
 *        ForeachCopyND (same-type copy) and ForeachCastND (cross-type cast).
 *        Uses per-core computation with prefix-sum-based flat-to-tensor index mapping.
 */

#ifndef FOREACH_COPY_SIMT_H
#define FOREACH_COPY_SIMT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator_list_tensor_intf.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/asc_bf16.h"
#include "foreach_copy_tiling_data.h"
#include "foreach_copy_tiling_key.h"
#include "simt_api/asc_simt.h"

namespace NsForeachCopy {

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

template <typename SrcT, typename DstT>
__simt_callee__ inline DstT CastValue(SrcT val)
{
    return static_cast<DstT>(val);
}

template <>
__simt_callee__ inline half CastValue<float, half>(float val)
{
    return __float2half_rn(val);
}

template <>
__simt_callee__ inline bfloat16_t CastValue<float, bfloat16_t>(float val)
{
    return __float2bfloat16_rn(val);
}

template <>
__simt_callee__ inline float CastValue<half, float>(half val)
{
    return __half2float(val);
}

template <>
__simt_callee__ inline float CastValue<bfloat16_t, float>(bfloat16_t val)
{
    return __bfloat162float(val);
}

template <typename T, typename IDX_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM_VF<IDX_T>) inline void ForeachCopyND(
    int32_t needCoreNum, int32_t tensorNum, int32_t tensorStart, int64_t tensorOffset, int64_t totalElements,
    GM_ADDR xList, GM_ADDR yList, __gm__ const int64_t* numels)
{
    if (totalElements <= 0) {
        return;
    }

    int64_t perCoreElements =
        (totalElements + static_cast<int64_t>(needCoreNum) - 1) / static_cast<int64_t>(needCoreNum);
    int64_t coreStart = static_cast<int64_t>(blockIdx.x) * perCoreElements;
    int64_t coreEnd = coreStart + perCoreElements;
    if (coreEnd > totalElements) {
        coreEnd = totalElements;
    }

    for (IDX_T elemIdx = static_cast<IDX_T>(coreStart + static_cast<int64_t>(threadIdx.x));
         elemIdx < static_cast<IDX_T>(coreEnd); elemIdx += static_cast<IDX_T>(blockDim.x)) {
        int32_t tensorIdx = tensorStart;
        int64_t prefix = 0;
        for (int32_t i = 0; i < tensorNum; ++i) {
            if (i < tensorStart) {
                prefix += numels[i];
                continue;
            }
            if (static_cast<int64_t>(elemIdx) < prefix + numels[i]) {
                tensorIdx = i;
                break;
            }
            prefix += numels[i];
        }
        int64_t inTensorOffset = static_cast<int64_t>(elemIdx) - prefix;

        if (inTensorOffset < numels[tensorIdx]) {
            __gm__ T* srcPtr = SimtGetTensorAddr<T>(xList, tensorIdx);
            __gm__ T* dstPtr = SimtGetTensorAddr<T>(yList, tensorIdx);
            dstPtr[inTensorOffset] = srcPtr[inTensorOffset];
        }
    }
}

template <typename SrcT, typename DstT, typename IDX_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM_VF<IDX_T>) inline void ForeachCastND(
    int32_t needCoreNum, int32_t tensorNum, int32_t tensorStart, int64_t tensorOffset, int64_t totalElements,
    GM_ADDR xList, GM_ADDR yList, __gm__ const int64_t* numels)
{
    if (totalElements <= 0) {
        return;
    }

    int64_t perCoreElements =
        (totalElements + static_cast<int64_t>(needCoreNum) - 1) / static_cast<int64_t>(needCoreNum);
    int64_t coreStart = static_cast<int64_t>(blockIdx.x) * perCoreElements;
    int64_t coreEnd = coreStart + perCoreElements;
    if (coreEnd > totalElements) {
        coreEnd = totalElements;
    }

    for (IDX_T elemIdx = static_cast<IDX_T>(coreStart + static_cast<int64_t>(threadIdx.x));
         elemIdx < static_cast<IDX_T>(coreEnd); elemIdx += static_cast<IDX_T>(blockDim.x)) {
        int32_t tensorIdx = tensorStart;
        int64_t prefix = 0;
        for (int32_t i = 0; i < tensorNum; ++i) {
            if (i < tensorStart) {
                prefix += numels[i];
                continue;
            }
            if (static_cast<int64_t>(elemIdx) < prefix + numels[i]) {
                tensorIdx = i;
                break;
            }
            prefix += numels[i];
        }
        int64_t inTensorOffset = static_cast<int64_t>(elemIdx) - prefix;

        if (inTensorOffset < numels[tensorIdx]) {
            __gm__ SrcT* srcPtr = SimtGetTensorAddr<SrcT>(xList, tensorIdx);
            __gm__ DstT* dstPtr = SimtGetTensorAddr<DstT>(yList, tensorIdx);
            dstPtr[inTensorOffset] = CastValue<SrcT, DstT>(srcPtr[inTensorOffset]);
        }
    }
}

template <typename T>
__aicore__ inline void ProcessSame(GM_ADDR x, GM_ADDR y, GM_ADDR tilingBuf)
{
    __gm__ const ForeachCopyTilingData* tilingData = reinterpret_cast<__gm__ const ForeachCopyTilingData*>(tilingBuf);

    int32_t needCoreNum = tilingData->needCoreNum;
    int32_t tensorNum = tilingData->tensorNum;
    int32_t tensorStart = tilingData->tensorStart;
    int64_t tensorOffset = tilingData->tensorOffset;
    int64_t totalElements = tilingData->totalElements;
    __gm__ const int64_t* numels = tilingData->numels;

    if (totalElements <= static_cast<int64_t>(INT32_MAX)) {
        using IDX_T = int32_t;
        asc_vf_call<ForeachCopyND<T, IDX_T>>(
            dim3(THREAD_NUM_VF<IDX_T>), needCoreNum, tensorNum, tensorStart, tensorOffset, totalElements,
            x, y, numels);
    } else {
        using IDX_T = int64_t;
        asc_vf_call<ForeachCopyND<T, IDX_T>>(
            dim3(THREAD_NUM_VF<IDX_T>), needCoreNum, tensorNum, tensorStart, tensorOffset, totalElements,
            x, y, numels);
    }
}

template <typename SrcT, typename DstT>
__aicore__ inline void ProcessCast(GM_ADDR x, GM_ADDR y, GM_ADDR tilingBuf)
{
    __gm__ const ForeachCopyTilingData* tilingData = reinterpret_cast<__gm__ const ForeachCopyTilingData*>(tilingBuf);

    int32_t needCoreNum = tilingData->needCoreNum;
    int32_t tensorNum = tilingData->tensorNum;
    int32_t tensorStart = tilingData->tensorStart;
    int64_t tensorOffset = tilingData->tensorOffset;
    int64_t totalElements = tilingData->totalElements;
    __gm__ const int64_t* numels = tilingData->numels;

    if (totalElements <= static_cast<int64_t>(INT32_MAX)) {
        using IDX_T = int32_t;
        asc_vf_call<ForeachCastND<SrcT, DstT, IDX_T>>(
            dim3(THREAD_NUM_VF<IDX_T>), needCoreNum, tensorNum, tensorStart, tensorOffset, totalElements,
            x, y, numels);
    } else {
        using IDX_T = int64_t;
        asc_vf_call<ForeachCastND<SrcT, DstT, IDX_T>>(
            dim3(THREAD_NUM_VF<IDX_T>), needCoreNum, tensorNum, tensorStart, tensorOffset, totalElements,
            x, y, numels);
    }
}

} // namespace NsForeachCopy

#endif // FOREACH_COPY_SIMT_H
