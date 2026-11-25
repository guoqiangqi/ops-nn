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
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_sync_functions.h"
#include "scatter_elements_v2_amax_config.h"

namespace ScatterElements {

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
// A block owns its output tile. SIMT lanes process different edges concurrently.
// Max over sortable integer keys is order-independent. For zeros and NaNs keep
// the earliest source position, so the original sign and NaN payload survive.
template <typename Bits, Bits Infinity>
__simt_vf__ __aicore__ LAUNCH_BOUND(FIRST_AXIS_MAX_THREADS) inline void ScatterFirstAxisMaxTile(
    __gm__ Bits* data, __gm__ const int64_t* index, __gm__ const Bits* src,
    uint32_t rows, uint32_t edges, uint32_t cols, uint32_t indexCols, bool includeSelf)
{
    constexpr uint32_t tileCells = MAX_TILE_ROWS * MAX_TILE_COLS;
    const uint32_t tileRows = cols <= MAX_TILE_COLS ? NARROW_TILE_ROWS : MAX_TILE_ROWS;
    __ubuf__ uint32_t best[3 * tileCells];
    auto* firstZero = best + tileCells;
    auto* firstNan = firstZero + tileCells;
    constexpr Bits sign = Bits(1) << (8 * sizeof(Bits) - 1);
    uint32_t colTiles = (cols - 1) / MAX_TILE_COLS + 1;
    uint32_t rowTiles = (rows - 1) / tileRows + 1;
    for (uint64_t tile = blockIdx.x; tile < uint64_t(colTiles) * rowTiles; tile += gridDim.x) {
        uint32_t c0 = (tile % colTiles) * MAX_TILE_COLS;
        uint32_t r0 = (tile / colTiles) * tileRows;
        uint32_t nr = rows - r0 < tileRows ? rows - r0 : tileRows;
        uint32_t nc = cols - c0 < MAX_TILE_COLS ? cols - c0 : MAX_TILE_COLS;
        for (uint32_t i = threadIdx.x; i < nr * nc; i += blockDim.x) {
            best[i] = 0;
            firstZero[i] = UINT32_MAX;
            firstNan[i] = UINT32_MAX;
        }
        asc_syncthreads();
        for (uint64_t i = threadIdx.x; i < uint64_t(edges) * nc; i += blockDim.x) {
            uint32_t e = i / nc;
            uint32_t c = i % nc;
            int64_t row = index[indexCols == 1 ? e : uint64_t(e) * cols + c0 + c];
            if (uint64_t(row) < r0 || uint64_t(row) >= uint64_t(r0) + nr) {
                continue;
            }
            uint32_t slot = (uint32_t(row) - r0) * nc + c;
            Bits bits = src[uint64_t(e) * cols + c0 + c];
            Bits mag = bits & ~sign;
            uint32_t key = (bits & sign) ? Bits(~bits) : Bits(bits ^ sign);
            if (mag > Infinity) {
                key = UINT32_MAX;
                asc_atomic_min(firstNan + slot, e);
            } else if (mag == 0) {
                key = sign;
                asc_atomic_min(firstZero + slot, e);
            }
            asc_atomic_max(best + slot, key);
        }
        asc_syncthreads();
        for (uint32_t i = threadIdx.x; i < nr * nc; i += blockDim.x) {
            uint32_t key = best[i];
            if (key != 0) { // All numeric keys, including negative infinity, are positive.
                uint32_t c = c0 + i % nc;
                uint64_t dst = uint64_t(r0 + i / nc) * cols + c;
                Bits value;
                if (key == UINT32_MAX || key == sign) {
                    uint32_t e = key == UINT32_MAX ? firstNan[i] : firstZero[i];
                    value = src[uint64_t(e) * cols + c];
                } else {
                    value = (key & sign) ? Bits(key ^ sign) : Bits(~key);
                }
                data[dst] = includeSelf ? OrderedMax<Bits, Infinity>(data[dst], value) : value;
            }
        }
        asc_syncthreads();
    }
}
} // namespace ScatterElements
#endif
