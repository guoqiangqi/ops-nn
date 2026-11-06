/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SCATTER_REDUCE_WORKSPACE_POLICY_H
#define SCATTER_REDUCE_WORKSPACE_POLICY_H

#include <algorithm>
#include <cstdint>
#include <limits>

namespace ScatterReduceWorkspace {
constexpr int64_t MIN_OUTPUT_ROWS = 32768;
constexpr uint64_t MIN_UPDATE_ELEMENTS = 8ULL * 1024 * 1024;
constexpr uint64_t TILE_TENSOR_BYTES = 32ULL * 1024 * 1024;
constexpr uint64_t MAX_COLUMN_TILES = 64;
// The arch22 legacy tiler rounds 192 KiB UB down to a multiple of 20480,
// then reserves half for FP32 output values and their int32 hit counts.
constexpr uint64_t OUTPUT_ELEMENTS_PER_CORE = (192ULL * 1024 / 20480 * 20480) / 2 / 8;

inline uint64_t GetTileColumns(int64_t rows, int64_t updates, int64_t columns, uint64_t indexBytes, uint64_t cores)
{
    constexpr uint64_t maxElements = std::numeric_limits<int32_t>::max();
    if (rows < MIN_OUTPUT_ROWS || updates <= 0 || columns <= 1 || cores == 0 || (indexBytes != 4 && indexBytes != 8)) {
        return 0;
    }
    const auto n = static_cast<uint64_t>(rows);
    const auto e = static_cast<uint64_t>(updates);
    const auto f = static_cast<uint64_t>(columns);
    if (n > maxElements / f || e > maxElements / f || e * f < MIN_UPDATE_ELEMENTS) {
        return 0;
    }
    // Bound the live transposed inputs, normalized indices and result copy.
    const uint64_t bytesPerColumn = n * 2 * sizeof(float) + e * (indexBytes + 2 * sizeof(float));
    const uint64_t pieces = (n + OUTPUT_ELEMENTS_PER_CORE - 1) / OUTPUT_ELEMENTS_PER_CORE;
    const uint64_t parallelColumns = std::max<uint64_t>(1, cores / pieces);
    const uint64_t tileColumns = std::min(TILE_TENSOR_BYTES / bytesPerColumn, parallelColumns);
    if (tileColumns == 0 || tileColumns >= f || (f + tileColumns - 1) / tileColumns > MAX_COLUMN_TILES) {
        return 0;
    }
    return tileColumns;
}
} // namespace ScatterReduceWorkspace
#endif
