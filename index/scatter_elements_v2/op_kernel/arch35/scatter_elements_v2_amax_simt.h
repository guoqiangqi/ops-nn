/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SCATTER_ELEMENTS_V2_AMAX_SIMT_H_
#define SCATTER_ELEMENTS_V2_AMAX_SIMT_H_

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

namespace ScatterElements {
constexpr uint32_t FIRST_AXIS_MAX_THREADS = 256;

// Work in the IEEE representation so subnormals, NaN and signed zero survive narrowing.
template <typename Bits, Bits Infinity>
__simt_callee__ inline Bits OrderedMax(Bits current, Bits next)
{
    constexpr Bits sign = Bits(1) << (8 * sizeof(Bits) - 1);
    const Bits left = current & ~sign;
    const Bits right = next & ~sign;
    if (left > Infinity || (left == 0 && right == 0)) {
        return current;
    }
    if (right > Infinity) {
        return next;
    }
    const Bits leftKey = (current & sign) ? Bits(~current) : Bits(current ^ sign);
    const Bits rightKey = (next & sign) ? Bits(~next) : Bits(next ^ sign);
    return rightKey > leftKey ? next : current;
}

// A lane owns one column. Exclusive ownership preserves source order across repeated
// destinations and avoids atomics. Reverse seeding leaves the first source at each hit.
template <typename Bits, Bits Infinity>
__simt_vf__ __aicore__ LAUNCH_BOUND(FIRST_AXIS_MAX_THREADS) inline void ScatterFirstAxisMax(
    __gm__ Bits* data, __gm__ const int64_t* index, __gm__ const Bits* src,
    uint32_t rows, uint32_t edges, uint32_t columns, uint32_t indexColumns, bool includeSelf)
{
    for (uint64_t c = blockIdx.x * blockDim.x + threadIdx.x; c < columns; c += gridDim.x * blockDim.x) {
        const uint32_t ic = indexColumns == 1 ? 0 : c;
        if (!includeSelf) {
            for (uint64_t e = edges; e > 0; --e) {
                const int64_t row = index[(e - 1) * indexColumns + ic];
                if (static_cast<uint64_t>(row) < rows) {
                    data[row * columns + c] = src[(e - 1) * columns + c];
                }
            }
        }
        for (uint64_t e = 0; e < edges; ++e) {
            const int64_t row = index[e * indexColumns + ic];
            if (static_cast<uint64_t>(row) < rows) {
                const uint64_t dst = row * columns + c;
                data[dst] = OrderedMax<Bits, Infinity>(data[dst], src[e * columns + c]);
            }
        }
    }
}
} // namespace ScatterElements
#endif
