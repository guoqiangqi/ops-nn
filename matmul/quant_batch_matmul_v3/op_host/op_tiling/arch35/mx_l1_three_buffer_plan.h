/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>

namespace optiling {
// Native MXFP8 only. Keep the existing half-L1 layout and scale double buffering.
// Capacity calculation only; on failure scaleKL1 is unchanged. Candidate selection belongs to Host.
inline bool TryComputeMxThreeBufferScaleKL1(uint64_t l1Bytes, uint64_t baseM, uint64_t baseN, uint64_t kL1,
                                uint64_t k, uint64_t& scaleKL1)
{
    constexpr uint64_t ALIGN_K = 64;
    constexpr uint64_t SCALE_PAIR_BYTES = 2;
    constexpr uint64_t MIN_SCALE_BLOCKS = 4;
    if (baseM == 0 || baseN == 0 || k == 0 || kL1 == 0 || kL1 % ALIGN_K != 0 ||
        baseM > l1Bytes || baseN > l1Bytes || l1Bytes > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    const uint64_t outer = baseM + baseN;
    // Division before multiplication also prevents overflow for invalid candidates.
    if (kL1 >= l1Bytes / outer) {
        return false;
    }
    const uint64_t abBytes = outer * kL1;
    const uint64_t halfL1 = l1Bytes / 2;
    if (abBytes >= halfL1 || abBytes >= l1Bytes / 3) {
        return false;
    }
    // End of the existing layout is max(L/2, 2D+S) + D+S.
    const uint64_t maxScaleBytes = std::min((l1Bytes - 3 * abBytes) / 2, halfL1 - abBytes);
    const uint64_t maxScaleBlocks = (maxScaleBytes / (outer * SCALE_PAIR_BYTES) * ALIGN_K) / kL1;
    const uint64_t kBlocks = k / kL1 + (k % kL1 != 0);
    if (maxScaleBlocks < std::min(MIN_SCALE_BLOCKS, kBlocks)) {
        return false;
    }
    const uint64_t selectedScaleKL1 = std::min(kBlocks, maxScaleBlocks) * kL1;
    if (selectedScaleKL1 > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    scaleKL1 = selectedScaleKL1;
    return true;
}
} // namespace optiling
