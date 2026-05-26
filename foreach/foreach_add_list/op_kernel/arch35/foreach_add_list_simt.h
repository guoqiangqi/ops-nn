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
 * \file foreach_add_list_simt.h
 * \brief SIMT kernel implementation for foreach_add_list operator.
 *        Computes y[i] = x1[i] + alpha * x2[i] on a tensor list.
 *
 * Performance optimizations applied:
 *   - R003: Template IDX_T to use int32_t when segment size <= INT32_MAX
 *           (avoids 64-bit arithmetic in VF inner loop).
 *   - R006: LAUNCH_BOUND template-parameterized by IDX_T width
 *           (uint32_t path: 1024 threads, uint64_t path: 512 threads).
 */

#ifndef FOREACH_ADD_LIST_SIMT_H
#define FOREACH_ADD_LIST_SIMT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator_list_tensor_intf.h"
#include "foreach_add_list_tiling_data.h"
#include "foreach_add_list_tiling_key.h"

namespace NsForeachAddList {

using namespace AscendC;

// R006: LAUNCH_BOUND adapts by index bit-width.
// Register pressure of this VF is extremely low (NONE class):
// only 3~5 IDX_T variables and 1 scalar alpha. uint32_t path can use 1024;
// uint64_t path uses 512 to stay safe.
template <typename IDX_T>
static constexpr uint32_t THREAD_NUM_VF =
    (sizeof(IDX_T) == 4) ? 1024 : 512;

// ========== Generic VF: FP16 / FP32 / INT32 ==========
//
// R003: IDX_T-templated index type allows 32-bit arithmetic when
// segElements fits in INT32_MAX (the common case for foreach lists).

template <typename T, typename IDX_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM_VF<IDX_T>)
inline void OpForeachAddListSimt(
    IDX_T segElements,
    T alphaScalar,
    __gm__ T* x1Seg,
    __gm__ T* x2Seg,
    __gm__ T* ySeg)
{
    IDX_T tid = static_cast<IDX_T>(AscendC::Simt::GetThreadIdx());
    IDX_T stride = static_cast<IDX_T>(AscendC::Simt::GetThreadNum());
    for (IDX_T idx = tid; idx < segElements; idx += stride) {
        ySeg[idx] = x1Seg[idx] + alphaScalar * x2Seg[idx];
    }
}

// ========== BF16 VF: cast to FP32, compute, cast back ==========

template <typename IDX_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM_VF<IDX_T>)
inline void OpForeachAddListSimtBF16(
    IDX_T segElements,
    float alphaScalar,
    __gm__ bfloat16_t* x1Seg,
    __gm__ bfloat16_t* x2Seg,
    __gm__ bfloat16_t* ySeg)
{
    IDX_T tid = static_cast<IDX_T>(AscendC::Simt::GetThreadIdx());
    IDX_T stride = static_cast<IDX_T>(AscendC::Simt::GetThreadNum());
    for (IDX_T idx = tid; idx < segElements; idx += stride) {
        float v1 = static_cast<float>(x1Seg[idx]);
        float v2 = static_cast<float>(x2Seg[idx]);
        float r = v1 + alphaScalar * v2;
        ySeg[idx] = static_cast<bfloat16_t>(r);
    }
}

// ========== Launch helper: choose int32_t or int64_t VF instance ==========

template <typename T>
__aicore__ inline void LaunchAddListVf(
    int64_t segElements, T alphaScalar,
    __gm__ T* x1Ptr, __gm__ T* x2Ptr, __gm__ T* yPtr)
{
    if (segElements <= static_cast<int64_t>(INT32_MAX)) {
        AscendC::Simt::VF_CALL<OpForeachAddListSimt<T, int32_t>>(
            AscendC::Simt::Dim3(THREAD_NUM_VF<int32_t>),
            static_cast<int32_t>(segElements),
            alphaScalar, x1Ptr, x2Ptr, yPtr);
    } else {
        AscendC::Simt::VF_CALL<OpForeachAddListSimt<T, int64_t>>(
            AscendC::Simt::Dim3(THREAD_NUM_VF<int64_t>),
            segElements, alphaScalar, x1Ptr, x2Ptr, yPtr);
    }
}

__aicore__ inline void LaunchAddListVfBF16(
    int64_t segElements, float alphaScalar,
    __gm__ bfloat16_t* x1Ptr, __gm__ bfloat16_t* x2Ptr,
    __gm__ bfloat16_t* yPtr)
{
    if (segElements <= static_cast<int64_t>(INT32_MAX)) {
        AscendC::Simt::VF_CALL<OpForeachAddListSimtBF16<int32_t>>(
            AscendC::Simt::Dim3(THREAD_NUM_VF<int32_t>),
            static_cast<int32_t>(segElements),
            alphaScalar, x1Ptr, x2Ptr, yPtr);
    } else {
        AscendC::Simt::VF_CALL<OpForeachAddListSimtBF16<int64_t>>(
            AscendC::Simt::Dim3(THREAD_NUM_VF<int64_t>),
            segElements, alphaScalar, x1Ptr, x2Ptr, yPtr);
    }
}

// ========== Process entry for generic types (FP16/FP32/INT32) ==========

template <typename T>
__aicore__ inline void Process(
    GM_ADDR x1List, GM_ADDR x2List, GM_ADDR alpha,
    GM_ADDR yList, GM_ADDR workspace, GM_ADDR tiling)
{
    __gm__ const ForeachAddListTilingData* td =
        reinterpret_cast<__gm__ const ForeachAddListTilingData*>(tiling);

    int32_t coreIdx = AscendC::GetBlockIdx();
    int32_t tensorCount = td->tensorCount;
    int64_t totalElements = td->totalElements;
    int64_t perCoreElements = td->perCoreElements;
    int64_t coreStart =
        static_cast<int64_t>(coreIdx) * perCoreElements;
    int64_t coreEnd = coreStart + perCoreElements;
    if (coreEnd > totalElements) {
        coreEnd = totalElements;
    }
    if (coreStart >= coreEnd) {
        return;
    }

    // Read alpha scalar from GM
    __gm__ T* alphaGm = (__gm__ T*)alpha;
    T alphaScalar = alphaGm[0];

    // Use ListTensorDesc to get per-tensor addresses
    ListTensorDesc x1Desc(reinterpret_cast<__gm__ void*>(x1List));
    ListTensorDesc x2Desc(reinterpret_cast<__gm__ void*>(x2List));
    ListTensorDesc yDesc(reinterpret_cast<__gm__ void*>(yList));

    __gm__ const int64_t* cumOffsets = td->cumulativeOffsets;

    // Iterate over tensors, find segments in [coreStart, coreEnd)
    int64_t prevCumOffset = 0;
    for (int32_t i = 0; i < tensorCount; i++) {
        int64_t curCumOffset = cumOffsets[i];
        int64_t tBegin = prevCumOffset;
        int64_t tEnd = curCumOffset;
        prevCumOffset = curCumOffset;

        if (tEnd <= coreStart) {
            continue;
        }
        if (tBegin >= coreEnd) {
            break;
        }

        int64_t segStart = (coreStart > tBegin) ? coreStart : tBegin;
        int64_t segEnd = (coreEnd < tEnd) ? coreEnd : tEnd;
        int64_t inTensorOffset = segStart - tBegin;
        int64_t segElements = segEnd - segStart;
        if (segElements <= 0) {
            continue;
        }

        __gm__ T* x1Ptr = x1Desc.GetDataPtr<T>(i) + inTensorOffset;
        __gm__ T* x2Ptr = x2Desc.GetDataPtr<T>(i) + inTensorOffset;
        __gm__ T* yPtr = yDesc.GetDataPtr<T>(i) + inTensorOffset;

        LaunchAddListVf<T>(
            segElements, alphaScalar, x1Ptr, x2Ptr, yPtr);
    }
}

// ========== Process entry for BF16 (alpha is FP32) ==========

__aicore__ inline void ProcessBF16(
    GM_ADDR x1List, GM_ADDR x2List, GM_ADDR alpha,
    GM_ADDR yList, GM_ADDR workspace, GM_ADDR tiling)
{
    __gm__ const ForeachAddListTilingData* td =
        reinterpret_cast<__gm__ const ForeachAddListTilingData*>(tiling);

    int32_t coreIdx = AscendC::GetBlockIdx();
    int32_t tensorCount = td->tensorCount;
    int64_t totalElements = td->totalElements;
    int64_t perCoreElements = td->perCoreElements;
    int64_t coreStart =
        static_cast<int64_t>(coreIdx) * perCoreElements;
    int64_t coreEnd = coreStart + perCoreElements;
    if (coreEnd > totalElements) {
        coreEnd = totalElements;
    }
    if (coreStart >= coreEnd) {
        return;
    }

    // BF16 input but alpha is FP32
    __gm__ float* alphaGm = (__gm__ float*)alpha;
    float alphaScalar = alphaGm[0];

    ListTensorDesc x1Desc(reinterpret_cast<__gm__ void*>(x1List));
    ListTensorDesc x2Desc(reinterpret_cast<__gm__ void*>(x2List));
    ListTensorDesc yDesc(reinterpret_cast<__gm__ void*>(yList));

    __gm__ const int64_t* cumOffsets = td->cumulativeOffsets;

    int64_t prevCumOffset = 0;
    for (int32_t i = 0; i < tensorCount; i++) {
        int64_t curCumOffset = cumOffsets[i];
        int64_t tBegin = prevCumOffset;
        int64_t tEnd = curCumOffset;
        prevCumOffset = curCumOffset;

        if (tEnd <= coreStart) {
            continue;
        }
        if (tBegin >= coreEnd) {
            break;
        }

        int64_t segStart = (coreStart > tBegin) ? coreStart : tBegin;
        int64_t segEnd = (coreEnd < tEnd) ? coreEnd : tEnd;
        int64_t inTensorOffset = segStart - tBegin;
        int64_t segElements = segEnd - segStart;
        if (segElements <= 0) {
            continue;
        }

        __gm__ bfloat16_t* x1Ptr =
            x1Desc.GetDataPtr<bfloat16_t>(i) + inTensorOffset;
        __gm__ bfloat16_t* x2Ptr =
            x2Desc.GetDataPtr<bfloat16_t>(i) + inTensorOffset;
        __gm__ bfloat16_t* yPtr =
            yDesc.GetDataPtr<bfloat16_t>(i) + inTensorOffset;

        LaunchAddListVfBF16(
            segElements, alphaScalar, x1Ptr, x2Ptr, yPtr);
    }
}

} // namespace NsForeachAddList

#endif // FOREACH_ADD_LIST_SIMT_H
