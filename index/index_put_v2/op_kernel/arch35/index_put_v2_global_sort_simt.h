/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INDEX_PUT_V2_GLOBAL_SORT_SIMT_H
#define INDEX_PUT_V2_GLOBAL_SORT_SIMT_H
#include <type_traits>
#include "kernel_operator.h"
#include "simt_api/common_functions.h"
#include "simt_api/asc_simt.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/asc_bf16.h"
#include "index_put_v2_tiling_data.h"

namespace IndexPutV2 {
using namespace AscendC;

template <typename T>
__simt_callee__ inline float GlobalSortSimtToFloat(T value)
{
    if constexpr (std::is_same<T, half>::value)
        return __half2float(value);
    else if constexpr (std::is_same<T, bfloat16_t>::value)
        return __bfloat162float(value);
    else
        return static_cast<float>(value);
}

template <typename T>
__simt_callee__ inline T GlobalSortSimtFromFloat(float value)
{
    if constexpr (std::is_same<T, half>::value)
        return __float2half(value);
    else if constexpr (std::is_same<T, bfloat16_t>::value)
        return __float2bfloat16(value);
    else
        return static_cast<T>(value);
}

__simt_callee__ inline void GlobalSortSimtOffsets(int64_t column, uint32_t dims, __ubuf__ const int64_t* layout,
                                                  int64_t& selfOffset, int64_t& valueOffset)
{
    selfOffset = 0;
    valueOffset = 0;
    for (uint32_t d = dims; d-- > 0;) {
        const int64_t coordinate = column % layout[d];
        column /= layout[d];
        selfOffset += coordinate * layout[LAYOUT_SELF_STRIDE_OFFSET + d];
        valueOffset += coordinate * layout[LAYOUT_VALUE_STRIDE_OFFSET + d];
    }
}

template <typename T, typename KeyT, typename PermT, bool ACCUMULATE>
__simt_vf__ __aicore__ __launch_bounds__(GLOBAL_SORT_PHASE3_THREADS) inline void GlobalSortSimtLocalRuns(
    int64_t rowBegin, int64_t rowEnd, int64_t m, int64_t colBegin, int64_t colCount, bool writeMetadata,
    int64_t indexedValueStride, uint32_t sliceDims, uint32_t row, uint32_t rows, uint64_t edgePitch,
    uint64_t columnMagic, uint64_t columnShift, __ubuf__ const int64_t* layout, __gm__ const KeyT* keys,
    __gm__ const PermT* perm, __gm__ const T* values, __gm__ T* output, __gm__ int64_t* meta, __gm__ float* partials)
{
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    const int64_t first = keys[rowBegin];
    const int64_t last = keys[rowEnd - 1];
    const bool front = rowBegin > 0 && first >= 0 && keys[rowBegin - 1] == first;
    const bool rear = rowEnd < m && last >= 0 && keys[rowEnd] == last;
    if constexpr (ACCUMULATE) {
        if (rows > 1 && writeMetadata && threadIdx.x == 0) {
            // One metadata writer; whole-row runs use REAR only, as in the SIMD path.
            meta[uint64_t(2 * row) * EDGE_META_SLOT_ELEMENTS] = front && !(rear && first == last) ? first : INVALID_KEY;
            meta[uint64_t(2 * row + 1) * EDGE_META_SLOT_ELEMENTS] = rear ? last : INVALID_KEY;
        }
    }
    const uint64_t elements = uint64_t(rowEnd - rowBegin) * colCount;
    for (uint64_t i = threadIdx.x; i < elements; i += blockDim.x) {
        const uint64_t localRow = Simt::UintDiv(i, columnMagic, columnShift);
        const int64_t begin = rowBegin + localRow;
        const int64_t column = colBegin + i - localRow * colCount;
        const int64_t key = keys[begin];
        if (key < 0 || (begin > rowBegin && keys[begin - 1] == key))
            continue;
        const bool left = begin == rowBegin && front;
        int64_t selfOffset, valueOffset;
        GlobalSortSimtOffsets(column, sliceDims, layout, selfOffset, valueOffset);
        if constexpr (!ACCUMULATE) {
            if (!left)
                output[key + selfOffset] = values[int64_t(perm[begin]) * indexedValueStride + valueOffset];
        } else {
            float sum = 0.0f;
            int64_t end = begin;
            do {
                sum += GlobalSortSimtToFloat(values[int64_t(perm[end]) * indexedValueStride + valueOffset]);
                ++end;
            } while (end < rowEnd && keys[end] == key);
            const bool right = end == rowEnd && rear;
            if (left || right) {
                const uint64_t slot = uint64_t(2 * row) + (right ? 1 : 0);
                partials[slot * edgePitch + column] = sum;
            } else {
                sum += GlobalSortSimtToFloat(output[key + selfOffset]);
                output[key + selfOffset] = GlobalSortSimtFromFloat<T>(sum);
            }
        }
    }
}

template <typename T, typename KeyT>
__simt_vf__ __aicore__ __launch_bounds__(GLOBAL_SORT_PHASE3_THREADS) inline void GlobalSortSimtMerge(
    int64_t rowBegin, int64_t rowEnd, int64_t m, int64_t colBegin, int64_t colEnd, uint32_t sliceDims, uint32_t row,
    uint32_t rows, uint64_t edgePitch, __ubuf__ const int64_t* layout, __gm__ const KeyT* keys, __gm__ T* output,
    __gm__ const int64_t* meta, __gm__ const float* partials)
{
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    const int64_t key = keys[rowEnd - 1];
    if (key < 0 || rowEnd == m || keys[rowEnd] != key || (rowBegin && keys[rowBegin - 1] == key))
        return;
    for (int64_t column = colBegin + threadIdx.x; column < colEnd; column += blockDim.x) {
        float sum = 0.0f;
        for (uint32_t r = row; r < rows; ++r) {
            uint64_t slot = uint64_t(2 * r + 1);
            if (meta[slot * EDGE_META_SLOT_ELEMENTS] != key) {
                --slot;
                if (meta[slot * EDGE_META_SLOT_ELEMENTS] != key)
                    break;
            }
            sum += partials[slot * edgePitch + column];
            if ((slot & 1) == 0)
                break;
        }
        int64_t selfOffset, valueOffset;
        GlobalSortSimtOffsets(column, sliceDims, layout, selfOffset, valueOffset);
        sum += GlobalSortSimtToFloat(output[key + selfOffset]);
        output[key + selfOffset] = GlobalSortSimtFromFloat<T>(sum);
    }
}

template <typename T, typename KeyT, typename PermT, bool ACCUMULATE>
__aicore__ inline void GlobalSortSimtProcess(TPipe& pipe, GM_ADDR values, GM_ADDR output, GM_ADDR workspace,
                                             const IndexPutV2GlobalSortTilingData& td)
{
    TBuf<QuePosition::VECCALC> layoutBuf;
    pipe.InitBuffer(layoutBuf, GLOBAL_SORT_SIMT_UB_BYTES);
    auto layout = layoutBuf.Get<int64_t>();
    for (uint32_t d = 0; d < td.sliceDims; ++d) {
        layout.SetValue(d, td.sliceSize[d]);
        layout.SetValue(LAYOUT_SELF_STRIDE_OFFSET + d, td.sliceSelfStride[d]);
        layout.SetValue(LAYOUT_VALUE_STRIDE_OFFSET + d, td.sliceValueStride[d]);
    }
    DataSyncBarrier<MemDsbT::UB>();
    auto* layoutPtr = reinterpret_cast<__ubuf__ const int64_t*>(layout.GetPhyAddr());
    auto* keys = reinterpret_cast<__gm__ const KeyT*>(workspace + td.wsSorted);
    auto* perm = reinterpret_cast<__gm__ const PermT*>(workspace + td.wsPerm);
    auto* meta = reinterpret_cast<__gm__ int64_t*>(workspace + td.wsEdgeMeta);
    auto* partials = reinterpret_cast<__gm__ float*>(workspace + td.wsEdgeSum);
    auto* outputPtr = reinterpret_cast<__gm__ T*>(output);
    const uint32_t row = GetBlockIdx() / td.cols;
    const uint32_t columnBlock = GetBlockIdx() % td.cols;
    const int64_t colBegin = int64_t(columnBlock) * td.colBlockFactor;
    const int64_t colCount = columnBlock + 1 == td.cols ? td.colTailBlockFactor : td.colBlockFactor;
    const int64_t rowBegin = row < td.rows ? int64_t(row) * td.rowBlockFactor : 0;
    const int64_t rowEnd = row < td.rows ? rowBegin + (row + 1 == td.rows ? td.rowTailBlockFactor : td.rowBlockFactor) :
                                           0;
    if (row < td.rows) {
        uint64_t magic = 0, shift = 0;
        GetUintDivMagicAndShift(magic, shift, static_cast<uint64_t>(colCount));
        asc_vf_call<GlobalSortSimtLocalRuns<T, KeyT, PermT, ACCUMULATE>>(
            dim3(GLOBAL_SORT_PHASE3_THREADS), rowBegin, rowEnd, td.m, colBegin, colCount, columnBlock == 0,
            td.indexedValueStride, td.sliceDims, row, td.rows, td.edgeSlotPitch / sizeof(float), magic, shift,
            layoutPtr, keys, perm, reinterpret_cast<__gm__ const T*>(values), outputPtr, meta, partials);
    }
    if constexpr (ACCUMULATE) {
        if (td.rows > 1) {
            // Every launched block participates, including blocks used only by Phase 1/SortLib.
            PipeBarrier<PIPE_ALL>();
            SyncAll();
            if (row < td.rows)
                asc_vf_call<GlobalSortSimtMerge<T, KeyT>>(dim3(GLOBAL_SORT_PHASE3_THREADS), rowBegin, rowEnd, td.m,
                                                          colBegin, colBegin + colCount, td.sliceDims, row, td.rows,
                                                          td.edgeSlotPitch / sizeof(float), layoutPtr, keys, outputPtr,
                                                          meta, partials);
        }
    }
}
} // namespace IndexPutV2
#endif
