/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file inplace_add.cpp
 * \brief inplace_add
 */

#include "kernel_operator.h"
#include "inplace_add_tiling_data.h"
#include "simt_api/common_functions.h"
#include "simt_api/asc_simt.h"
#include <limits>
#include <type_traits>

namespace {
using namespace AscendC;

constexpr uint32_t THREAD_NUM = 1024;

template <typename T>
__simt_callee__ __aicore__ inline T AddValue(T lhs, T rhs)
{
    if constexpr (std::is_integral<T>::value && std::is_signed<T>::value) {
        using UnsignedT = typename std::make_unsigned<T>::type;
        UnsignedT sum = static_cast<UnsignedT>(lhs);
        sum = static_cast<UnsignedT>(sum + static_cast<UnsignedT>(rhs));
        constexpr UnsignedT signedMax = static_cast<UnsignedT>(std::numeric_limits<T>::max());
        if (sum <= signedMax) {
            return static_cast<T>(sum);
        }
        const UnsignedT magnitude = static_cast<UnsignedT>(static_cast<UnsignedT>(0) - sum);
        if (magnitude == signedMax + static_cast<UnsignedT>(1)) {
            return std::numeric_limits<T>::min();
        }
        return static_cast<T>(-static_cast<T>(magnitude));
    }
    return static_cast<T>(lhs + rhs);
}

__simt_callee__ __aicore__ inline int64_t NormalizeIndex(int32_t index, int32_t n)
{
    int64_t normalized = static_cast<int64_t>(index) % static_cast<int64_t>(n);
    if (normalized < 0) {
        normalized += static_cast<int64_t>(n);
    }
    return normalized;
}

template <typename T>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM) inline void InplaceAddCompute(
    int32_t needCoreNum, int64_t coreId, int32_t n, int32_t k, int64_t rowSize, int32_t perCoreN, __gm__ T* xGm,
    __gm__ int32_t* indicesGm, __gm__ T* vGm, __gm__ T* yGm)
{
    if (needCoreNum <= 0 || coreId < 0 || coreId >= static_cast<int64_t>(needCoreNum)) {
        return;
    }
    int64_t startRow = coreId * static_cast<int64_t>(perCoreN);
    int64_t endRow = startRow + static_cast<int64_t>(perCoreN);
    if (endRow > static_cast<int64_t>(n)) {
        endRow = static_cast<int64_t>(n);
    }
    if (startRow >= endRow) {
        return;
    }

    for (int64_t row = startRow; row < endRow; ++row) {
        int64_t rowBase = row * rowSize;
        int64_t offset = static_cast<int64_t>(threadIdx.x);
        while (offset < rowSize) {
            yGm[rowBase + offset] = xGm[rowBase + offset];
            if (rowSize - offset <= static_cast<int64_t>(THREAD_NUM)) {
                break;
            }
            offset += static_cast<int64_t>(THREAD_NUM);
        }
    }

    for (int64_t kIdx = 0; kIdx < static_cast<int64_t>(k); ++kIdx) {
        int64_t dstRow = NormalizeIndex(indicesGm[kIdx], n);
        if (dstRow < startRow || dstRow >= endRow) {
            continue;
        }
        int64_t vBase = kIdx * rowSize;
        int64_t yBase = static_cast<int64_t>(dstRow) * rowSize;
        int64_t offset = static_cast<int64_t>(threadIdx.x);
        while (offset < rowSize) {
            yGm[yBase + offset] = AddValue(yGm[yBase + offset], vGm[vBase + offset]);
            if (rowSize - offset <= static_cast<int64_t>(THREAD_NUM)) {
                break;
            }
            offset += static_cast<int64_t>(THREAD_NUM);
        }
    }
}

template <typename T, int64_t ELEMENTS_PER_VALUE = INPLACE_ADD_SCALAR_COMPONENT_COUNT>
__aicore__ inline void Process(GM_ADDR x, GM_ADDR indices, GM_ADDR v, GM_ADDR y, const InplaceAddTilingData* tilingData)
{
    __gm__ T* xGm = reinterpret_cast<__gm__ T*>(x);
    __gm__ int32_t* indicesGm = reinterpret_cast<__gm__ int32_t*>(indices);
    __gm__ T* vGm = reinterpret_cast<__gm__ T*>(v);
    __gm__ T* yGm = reinterpret_cast<__gm__ T*>(y);
    int64_t coreIdx = static_cast<int64_t>(GetBlockIdx());
    int64_t rowSize = tilingData->innerSize * ELEMENTS_PER_VALUE;

    asc_vf_call<InplaceAddCompute<T>>(dim3(THREAD_NUM), tilingData->needCoreNum, coreIdx, tilingData->n, tilingData->k,
                                      rowSize, tilingData->perCoreN, xGm, indicesGm, vGm, yGm);
}

} // namespace

extern "C" __global__ __aicore__ void inplace_add(GM_ADDR x, GM_ADDR indices, GM_ADDR v, GM_ADDR y, GM_ADDR workspace,
                                                  GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(InplaceAddTilingData);
    GET_TILING_DATA_WITH_STRUCT(InplaceAddTilingData, tilingData, tiling);
    if (tilingData.needCoreNum == 0 || tilingData.n <= 0 || tilingData.innerSize <= 0) {
        return;
    }
#if ORIG_DTYPE_X == DT_COMPLEX32
    Process<half, INPLACE_ADD_COMPLEX_COMPONENT_COUNT>(x, indices, v, y, &tilingData);
#elif ORIG_DTYPE_X == DT_COMPLEX64
    Process<float, INPLACE_ADD_COMPLEX_COMPONENT_COUNT>(x, indices, v, y, &tilingData);
#else
    Process<DTYPE_X>(x, indices, v, y, &tilingData);
#endif
}
