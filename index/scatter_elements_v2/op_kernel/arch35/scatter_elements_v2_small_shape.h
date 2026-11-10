/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SCATTER_ELEMENTS_V2_SMALL_SHAPE_H_
#define SCATTER_ELEMENTS_V2_SMALL_SHAPE_H_

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "scatter_elements_v2_common.h"

namespace ScatterElements {
template <typename T, typename IndexT, uint32_t Rank, uint32_t Dim, bool SingleRow>
__simt_vf__ __aicore__ LAUNCH_BOUND(USED_THREAD1024) inline void ScatterSmallShapeNone(
    __gm__ T* var, __gm__ const IndexT* indices, __gm__ const T* updates, uint32_t count, uint32_t dataStride,
    uint32_t indicesStride, uint32_t updatesStride)
{
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        if constexpr (Rank == 1) {
            var[static_cast<uint32_t>(indices[i])] = updates[i];
        } else {
            const uint32_t row = SingleRow ? 0 : i / indicesStride;
            const uint32_t col = i - row * indicesStride;
            uint32_t target;
            if constexpr (Dim == 0) {
                target = static_cast<uint32_t>(indices[i]) * dataStride + col;
            } else {
                target = row * dataStride + static_cast<uint32_t>(indices[i]);
            }
            var[target] = updates[row * updatesStride + col];
        }
    }
}

template <typename T, typename IndexT, uint32_t Rank, uint32_t Dim = 0, bool SingleRow = false>
__aicore__ inline void LaunchScatterSmallShapeRank(__gm__ T* var, __gm__ const IndexT* indices, __gm__ const T* updates,
                                                   const ScatterElementsV2SmallShapeTilingData* td)
{
    uint32_t dataStride = 1;
    uint32_t indicesStride = 1;
    uint32_t updatesStride = 1;
    if constexpr (Rank == 2) {
        // Pass strides as scalar arguments so SIMT threads do not reload tiling data.
        dataStride = td->dataStride;
        indicesStride = td->indicesStride;
        updatesStride = td->updatesStride;
    }
    asc_vf_call<ScatterSmallShapeNone<T, IndexT, Rank, Dim, SingleRow>>(
        dim3(td->threads), var, indices, updates, td->allAxis, dataStride, indicesStride, updatesStride);
}

template <typename T, typename IndexT>
__aicore__ inline void LaunchScatterSmallShapeNone(GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
                                                   const ScatterElementsV2SmallShapeTilingData* td)
{
    auto dst = reinterpret_cast<__gm__ T*>(var);
    auto idx = reinterpret_cast<__gm__ const IndexT*>(indices);
    auto src = reinterpret_cast<__gm__ const T*>(updates);
    if (td->rank == 1) {
        LaunchScatterSmallShapeRank<T, IndexT, 1>(dst, idx, src, td);
    } else if (td->rank == 2) {
        if (td->allAxis <= td->indicesStride && td->dim == 0) {
            LaunchScatterSmallShapeRank<T, IndexT, 2, 0, true>(dst, idx, src, td);
        } else if (td->allAxis <= td->indicesStride) {
            LaunchScatterSmallShapeRank<T, IndexT, 2, 1, true>(dst, idx, src, td);
        } else if (td->dim == 0) {
            LaunchScatterSmallShapeRank<T, IndexT, 2, 0>(dst, idx, src, td);
        } else {
            LaunchScatterSmallShapeRank<T, IndexT, 2, 1>(dst, idx, src, td);
        }
    }
}
} // namespace ScatterElements

#endif
