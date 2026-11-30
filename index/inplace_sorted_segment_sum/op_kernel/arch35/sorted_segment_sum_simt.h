/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SORTED_SEGMENT_SUM_SIMT_H
#define SORTED_SEGMENT_SUM_SIMT_H

#include <type_traits>

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "sorted_segment_sum_tiling_data.h"

namespace SortedSegmentSum {
using namespace AscendC;

template <typename DataT, typename IndexT>
__simt_vf__ __aicore__ LAUNCH_BOUND(SORTED_SEGMENT_SUM_THREADS) inline void SumSegments(
    __gm__ DataT* destination, const __gm__ DataT* source, const __gm__ IndexT* indices,
    int64_t rows, int64_t groups, int64_t width, int64_t elements, int32_t blockIdx, int32_t blockCount)
{
    const bool scalar = width == 1;
    const int64_t threadCount = Simt::GetThreadNum();
    const int64_t stride = blockCount * threadCount;
    for (int64_t i = blockIdx * threadCount + Simt::GetThreadIdx(); i < elements; i += stride) {
        const int64_t outputRow = scalar ? i : i / width;
        const int64_t outer = outputRow / groups;
        const int64_t group = outputRow - outer * groups;
        const int64_t column = scalar ? 0 : i - outputRow * width;

        // Each thread owns a single output element. Find the first matching row
        // and accumulate every contribution in increasing source-row order.
        int64_t first = 0;
        int64_t last = rows;
        while (first < last) {
            const int64_t middle = first + (last - first) / 2;
            if (indices[middle] < group) {
                first = middle + 1;
            } else {
                last = middle;
            }
        }
        if constexpr (!std::is_same_v<DataT, float>) {
            // Leave empty segments untouched, including their low-precision bit patterns.
            if (first == rows || indices[first] != group) {
                continue;
            }
        }
        float sum = static_cast<float>(destination[i]);
        const int64_t sourceOffset = outer * rows * width + column;
        for (int64_t row = first; row < rows && indices[row] == group; ++row) {
            sum += static_cast<float>(source[sourceOffset + row * width]);
        }
        destination[i] = static_cast<DataT>(sum);
    }
}
} // namespace SortedSegmentSum

#endif
