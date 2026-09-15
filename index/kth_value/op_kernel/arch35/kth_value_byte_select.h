/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KTH_VALUE_BYTE_SELECT_H
#define KTH_VALUE_BYTE_SELECT_H

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "common/small_axis_two_stage_base.h"

namespace KthValue {
constexpr uint32_t BYTE_SELECT_MODE = 1U;
constexpr uint32_t BYTE_SELECT_WARP_SIZE = 32U;
constexpr uint32_t BYTE_SELECT_MAX_AXIS = 384U;
constexpr int32_t BYTE_SELECT_UPPER_SENTINEL = 256;
constexpr int32_t BYTE_SELECT_LOWER_SENTINEL = -129;
constexpr int32_t BYTE_SELECT_BINARY_RADIX = 2;

// One warp selects a byte row without sorting; cached keys avoid repeated UB loads.
template <typename T>
__simt_vf__ LAUNCH_BOUND(SmallAxisCommon::TWO_STAGE_THREAD_NUM) __aicore__
    void SimtSelectByteRows(uint32_t rows, uint32_t cols, uint32_t kth, uint64_t outputStart, __ubuf__ T* input,
                            __gm__ volatile T* values, __gm__ volatile int64_t* indices)
{
    constexpr uint32_t lanes = BYTE_SELECT_WARP_SIZE;
    constexpr uint32_t chunks = BYTE_SELECT_MAX_AXIS / lanes;
    uint32_t lane = static_cast<uint32_t>(threadIdx.x) % lanes;
    uint32_t warp = static_cast<uint32_t>(threadIdx.x) / lanes;
    for (uint32_t row = warp; row < rows; row += SmallAxisCommon::TWO_STAGE_THREAD_NUM / lanes) {
        int32_t keys[chunks];
        int32_t low = BYTE_SELECT_UPPER_SENTINEL;
        int32_t high = BYTE_SELECT_LOWER_SENTINEL;
#pragma unroll
        for (uint32_t c = 0; c < chunks; ++c) {
            uint32_t col = c * lanes + lane;
            int32_t value = col < cols ? static_cast<int32_t>(input[row * cols + col]) : BYTE_SELECT_UPPER_SENTINEL;
            keys[c] = value;
            if (col < cols) {
                low = value < low ? value : low;
                high = value > high ? value : high;
            }
        }
        low = asc_reduce_min(low);
        high = asc_reduce_max(high);
        if (low == high) {
            if (lane == 0) {
                values[outputStart + row] = static_cast<T>(low);
                indices[outputStart + row] = kth;
            }
            continue;
        }
        while (low < high) {
            int32_t mid = low + (high - low) / BYTE_SELECT_BINARY_RADIX;
            uint32_t count = 0;
#pragma unroll
            for (uint32_t c = 0; c < chunks; ++c) {
                count += keys[c] <= mid ? 1U : 0U;
            }
            count = asc_reduce_add(count);
            if (count > kth) {
                high = mid;
            } else {
                low = mid + 1;
            }
        }
        uint32_t less = 0;
#pragma unroll
        for (uint32_t c = 0; c < chunks; ++c) {
            less += keys[c] < low ? 1U : 0U;
        }
        less = asc_reduce_add(less);
        uint32_t rank = kth - less;
#pragma unroll
        for (uint32_t c = 0; c < chunks; ++c) {
            uint32_t match = keys[c] == low ? 1U : 0U;
            uint32_t count = asc_reduce_add(match);
            if (rank < count) {
                uint32_t prefix = match;
#pragma unroll
                for (uint32_t shift = 1; shift < lanes; shift *= BYTE_SELECT_BINARY_RADIX) {
                    uint32_t before = asc_shfl_up(prefix, shift);
                    if (lane >= shift) {
                        prefix += before;
                    }
                }
                uint32_t selected = match != 0 && prefix == rank + 1 ? c * lanes + lane : cols;
                selected = asc_reduce_min(selected);
                if (lane == 0) {
                    values[outputStart + row] = static_cast<T>(low);
                    indices[outputStart + row] = selected;
                }
                break;
            }
            rank -= count;
        }
    }
}

} // namespace KthValue

#endif
