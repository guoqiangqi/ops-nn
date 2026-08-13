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
#include "simt_api/device_sync_functions.h"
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

    const int64_t threadId = static_cast<int64_t>(threadIdx.x);
    const int64_t threadNum = static_cast<int64_t>(THREAD_NUM);

    // Copy phase. The core's rows are flattened into one element range so that
    // thread occupancy no longer depends on rowSize: a rank-1 tensor has
    // rowSize == 1, which used to leave 1023 of the 1024 threads idle on every
    // row and turned the copy into one element per iteration.
    const int64_t copyBase = startRow * rowSize;
    const int64_t copyCount = (endRow - startRow) * rowSize;
    for (int64_t offset = threadId; offset < copyCount; offset += threadNum) {
        yGm[copyBase + offset] = xGm[copyBase + offset];
    }

    // The two phases touch the same rows, so the block must finish copying before
    // any thread starts accumulating; without this a fast warp could add into a
    // row that a slower warp then overwrites with the pristine x value.
    asc_syncthreads();

    // Accumulate phase. The block is split into groups of `groupSize` threads;
    // each group owns whole indices and its threads share the row.
    //
    // The original code was the groupSize == THREAD_NUM special case: the whole
    // block walked one index at a time, so the scan was serial and every
    // iteration paid a full, unpipelined GM round trip for indicesGm[kIdx]
    // (measured at ~0.92us, which made the kernel's cost a function of K alone --
    // 60ms at K = 65536 regardless of dtype or shape).
    //
    // groupSize is the largest power of two with groupSize * k <= THREAD_NUM, so
    // the two ends behave sensibly and the middle interpolates:
    //   k >= THREAD_NUM -> groupSize 1: every thread owns its own indices and the
    //                      scan is THREAD_NUM-way parallel.
    //   k <= 1          -> groupSize THREAD_NUM: the whole block shares one row,
    //                      exactly the original behaviour.
    // Sizing instead from the number of indices *expected* to survive the row
    // filter was tried and measured worse overall (mean folded G/N 1.43 -> 1.02):
    // it idles most of the block on the many-cores-few-matches shapes.
    int64_t claimed = static_cast<int64_t>(k);
    if (claimed < 1) {
        claimed = 1;
    }
    int64_t groupSize = 1;
    int32_t groupShift = 0;
    while (groupSize * 2 * claimed <= threadNum) {
        groupSize *= 2;
        ++groupShift;
    }
    // groupSize is a power of two by construction, so the split is a shift and a
    // mask; a runtime divide here costs more than the work it schedules.
    const int64_t groupCount = threadNum >> groupShift;
    const int64_t groupId = threadId >> groupShift;
    const int64_t laneId = threadId & (groupSize - 1);

    // Staging the index loads INDEX_BATCH at a time to overlap their latency was
    // tried and measured worse everywhere (mean G/N 1.02 -> 0.78): the batch array
    // costs registers and breaks the coalescing of the straight-line scan.
    const int64_t kCount = static_cast<int64_t>(k);
    for (int64_t kIdx = groupId; kIdx < kCount; kIdx += groupCount) {
        int64_t dstRow = NormalizeIndex(indicesGm[kIdx], n);
        if (dstRow < startRow || dstRow >= endRow) {
            continue;
        }
        int64_t vBase = kIdx * rowSize;
        int64_t yBase = dstRow * rowSize;
        for (int64_t offset = laneId; offset < rowSize; offset += groupSize) {
            yGm[yBase + offset] = AddValue(yGm[yBase + offset], vGm[vBase + offset]);
        }
    }
}

// Column split, used when the tensor has fewer rows than there are cores.
//
// The row split above hands each core a range of rows, so a 16-row tensor puts
// work on 16 of the 56 cores and idles the other 40 -- measured at 388us for a
// 16 x 65536 int32 case, an effective 31 GB/s against the 1122 GB/s the copy
// reaches when every core is busy. Splitting the row instead of the tensor keeps
// all of them fed: core c owns columns [colStart, colEnd) of *every* row.
//
// Ownership is still disjoint across cores -- a core only ever touches its own
// columns, in both phases -- so this needs no cross-core barrier, unlike an index
// split (see the performance record for why that route is blocked).
template <typename T>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM) inline void InplaceAddComputeByColumn(
    int64_t colStart, int64_t colEnd, int32_t n, int32_t k, int64_t rowSize, int32_t groupShift, __gm__ T* xGm,
    __gm__ int32_t* indicesGm, __gm__ T* vGm, __gm__ T* yGm)
{
    const int64_t colWidth = colEnd - colStart;
    if (colWidth <= 0) {
        return;
    }
    const int64_t threadId = static_cast<int64_t>(threadIdx.x);
    const int64_t threadNum = static_cast<int64_t>(THREAD_NUM);

    // Copy phase. The core's slice is n segments of colWidth elements; flattening
    // them costs one divide per element but keeps every thread busy even when the
    // slice is narrower than the block, which is the whole point of this path.
    const int64_t copyTotal = static_cast<int64_t>(n) * colWidth;
    for (int64_t element = threadId; element < copyTotal; element += threadNum) {
        const int64_t row = element / colWidth;
        const int64_t index = row * rowSize + colStart + (element - row * colWidth);
        yGm[index] = xGm[index];
    }

    asc_syncthreads();

    // Accumulate phase. Every index lands somewhere in this core's columns -- there
    // is no row-ownership filter to fail -- so the group size follows k directly,
    // exactly as in the row split.
    const int64_t groupSize = static_cast<int64_t>(1) << groupShift;
    const int64_t groupCount = threadNum >> groupShift;
    const int64_t groupId = threadId >> groupShift;
    const int64_t laneId = threadId & (groupSize - 1);

    const int64_t kCount = static_cast<int64_t>(k);
    for (int64_t kIdx = groupId; kIdx < kCount; kIdx += groupCount) {
        const int64_t yBase = NormalizeIndex(indicesGm[kIdx], n) * rowSize;
        const int64_t vBase = kIdx * rowSize;
        for (int64_t offset = colStart + laneId; offset < colEnd; offset += groupSize) {
            yGm[yBase + offset] = AddValue(yGm[yBase + offset], vGm[vBase + offset]);
        }
    }
}

// Largest power of two with groupSize * k <= THREAD_NUM.
__aicore__ inline int32_t PickGroupShift(int32_t k)
{
    const int64_t threadNum = static_cast<int64_t>(THREAD_NUM);
    int64_t claimed = static_cast<int64_t>(k);
    if (claimed < 1) {
        claimed = 1;
    }
    int64_t groupSize = 1;
    int32_t groupShift = 0;
    while (groupSize * 2 * claimed <= threadNum) {
        groupSize *= 2;
        ++groupShift;
    }
    return groupShift;
}

template <typename T, int64_t ELEMENTS_PER_VALUE = INPLACE_ADD_SCALAR_COMPONENT_COUNT>
__aicore__ inline void Process(GM_ADDR x, GM_ADDR indices, GM_ADDR v, GM_ADDR y, const InplaceAddTilingData* tilingData)
{
    __gm__ T* xGm = reinterpret_cast<__gm__ T*>(x);
    __gm__ int32_t* indicesGm = reinterpret_cast<__gm__ int32_t*>(indices);
    __gm__ T* vGm = reinterpret_cast<__gm__ T*>(v);
    __gm__ T* yGm = reinterpret_cast<__gm__ T*>(y);
    const int64_t coreIdx = static_cast<int64_t>(GetBlockIdx());
    const int64_t rowSize = tilingData->innerSize * ELEMENTS_PER_VALUE;
    const int64_t coreNum = static_cast<int64_t>(tilingData->needCoreNum);
    const int64_t n = static_cast<int64_t>(tilingData->n);

    // Fewer rows than cores means the row split cannot fill the grid, so cut the
    // row instead. The second condition keeps the tiny shapes on the row split:
    // if the row is also shorter than the core count there is nothing to gain and
    // the whole tensor is a few thousand elements anyway.
    if (n < coreNum && rowSize >= coreNum) {
        const int64_t perCoreCol = (rowSize + coreNum - 1) / coreNum;
        int64_t colStart = coreIdx * perCoreCol;
        int64_t colEnd = colStart + perCoreCol;
        if (colStart > rowSize) {
            colStart = rowSize;
        }
        if (colEnd > rowSize) {
            colEnd = rowSize;
        }
        asc_vf_call<InplaceAddComputeByColumn<T>>(dim3(THREAD_NUM), colStart, colEnd, tilingData->n, tilingData->k,
                                                  rowSize, PickGroupShift(tilingData->k), xGm, indicesGm, vGm, yGm);
        return;
    }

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
