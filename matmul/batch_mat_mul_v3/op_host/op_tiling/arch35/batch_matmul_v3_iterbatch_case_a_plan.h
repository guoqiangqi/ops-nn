/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Case A output tile selection from the standalone events-k1 planner.
#pragma once
#include <algorithm>
#include <cstdint>

namespace optiling {
namespace batch_matmul_v3_advanced {
struct IterBatchCaseATile {
    uint32_t baseM = 0;
    uint32_t baseN = 0;
    uint32_t baseK = 0;
};

inline bool SelectIterBatchCaseATile(uint32_t m, uint32_t n, uint32_t k, uint64_t l0ABytes, uint64_t l0BBytes,
                                     uint64_t l0CBytes, IterBatchCaseATile& tile)
{
    tile = {};
    if (m == 0 || n == 0 || k == 0 || m > 65520 || n > 65520 || k > 65520) {
        return false;
    }
    const uint32_t alignedM = (m + 15) / 16 * 16;
    const uint32_t alignedN = (n + 15) / 16 * 16;
    const uint32_t alignedK = (k + 15) / 16 * 16;
    uint64_t bestArea = 0;
    for (uint32_t bm = std::min(alignedM, 4080U) / 16 * 16; bm >= 16; bm -= 16) {
        if (alignedM % bm != 0) {
            continue;
        }
        for (uint32_t bn = std::min(alignedN, 4080U) / 16 * 16; bn >= 16; bn -= 16) {
            if (alignedN % bn != 0 || 4ULL * bm * bn > l0CBytes) {
                continue;
            }
            // Two 16-bit L0A/B slots; one FP32 L0C output tile.
            const uint64_t aCap = l0ABytes / (4ULL * bm);
            const uint64_t bCap = l0BBytes / (4ULL * bn);
            const uint32_t cap = static_cast<uint32_t>(std::min({aCap, bCap, uint64_t(4080), uint64_t(alignedK)}));
            uint32_t bk = cap / 16 * 16;
            while (bk >= 16 && alignedK % bk != 0) {
                bk -= 16;
            }
            if (bk == 0) {
                continue;
            }
            const uint64_t area = uint64_t(bm) * bn;
            const uint32_t shortDim = alignedM < alignedN ? bm : bn;
            const uint32_t bestShort = alignedM < alignedN ? tile.baseM : tile.baseN;
            if (area > bestArea || (area == bestArea && shortDim > bestShort) ||
                (area == bestArea && shortDim == bestShort && bk > tile.baseK)) {
                tile = {bm, bn, bk};
                bestArea = area;
            }
        }
    }
    return tile.baseK != 0;
}
} // namespace batch_matmul_v3_advanced
} // namespace optiling
