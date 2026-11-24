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
 * \file scatter_nd_update_fast.h
 * \brief scatter_nd_update small-shape fast path (arch35)
 */

#ifndef SCATTER_ND_UPDATE_FAST_H
#define SCATTER_ND_UPDATE_FAST_H

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "scatter_nd_update_struct.h"

namespace ScatterNdUpdate {
using namespace AscendC;

constexpr uint32_t FAST_THREADS_MAX = 1024;
constexpr uint32_t FAST_THREADS_MIN = 64;

// 语义与原 SIMT 路径一致：负/越界索引跳过；重复目标为非确定覆盖（门控已排除确定性模板与
// 排序路径）。每核处理 updateElems 的连续切片：updates 读侧连续，var 写侧行内连续。
template <typename T, typename IDX_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(FAST_THREADS_MAX) inline void ScatterNdUpdateFastVf(
    __gm__ T* __restrict varGm, const __gm__ IDX_T* __restrict idxGm, const __gm__ T* __restrict updGm,
    uint32_t begin, uint32_t end, uint32_t afterAxis, uint32_t divShift, uint32_t divPow2, uint32_t varRows)
{
    for (uint32_t g = begin + threadIdx.x; g < end; g += blockDim.x) {
        uint32_t row = (divPow2 != 0u) ? (g >> divShift) : (g / afterAxis);
        uint32_t col = g - row * afterAxis;
        IDX_T idx = idxGm[row];
        if (idx >= 0 && static_cast<uint64_t>(idx) < static_cast<uint64_t>(varRows)) {
            varGm[static_cast<uint64_t>(idx) * afterAxis + col] = updGm[g];
        }
    }
}

template <typename T, typename IDX_T>
__aicore__ inline void ScatterNdUpdateFastCompute(GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR tiling)
{
    const __gm__ ScatterNdUpdateFastHeader* hdr = reinterpret_cast<const __gm__ ScatterNdUpdateFastHeader*>(tiling);
    uint32_t blockDim = hdr->blockDim;
    uint32_t updateElems = hdr->updateElems;
    uint32_t afterAxis = hdr->afterAxis;
    uint32_t varRows = hdr->varRows;
    uint32_t divShift = hdr->divShift;
    uint32_t divPow2 = hdr->divPow2;
    if (updateElems == 0u || afterAxis == 0u || blockDim == 0u) {
        return;
    }

    uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
    if (blockIdx >= blockDim) {
        return;
    }
    uint32_t elemsPerCore = (updateElems + blockDim - 1u) / blockDim;
    uint32_t begin = elemsPerCore * blockIdx;
    uint32_t end = begin + elemsPerCore;
    if (end > updateElems) {
        end = updateElems;
    }
    if (begin >= end) {
        return;
    }

    uint32_t active = end - begin;
    uint32_t threads = (active + FAST_THREADS_MIN - 1u) / FAST_THREADS_MIN * FAST_THREADS_MIN;
    if (threads > FAST_THREADS_MAX) {
        threads = FAST_THREADS_MAX;
    }
    asc_vf_call<ScatterNdUpdateFastVf<T, IDX_T>>(dim3(threads), (__gm__ T*)var, (const __gm__ IDX_T*)indices,
                                                 (const __gm__ T*)updates, begin, end, afterAxis, divShift, divPow2,
                                                 varRows);
}
} // namespace ScatterNdUpdate

#endif // SCATTER_ND_UPDATE_FAST_H
