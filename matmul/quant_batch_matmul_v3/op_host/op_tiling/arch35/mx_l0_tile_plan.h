/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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

namespace optiling {
struct MxL0TilePlan {
    uint32_t madM = 0;
    uint32_t madN = 0;
    uint32_t madK = 0;
};

// Native FP8, FP32 accumulation. No case-shape whitelist; capacities come from platform info.
inline MxL0TilePlan SelectMxL0TilePlan(uint64_t baseM, uint64_t baseN, uint64_t kL1,
                                    uint64_t l0aBytes, uint64_t l0bBytes, uint64_t l0cBytes,
                                    bool transA, bool transB)
{
    constexpr uint64_t K_ALIGN = 64;
    if (baseM == 0 || baseN == 0 || kL1 == 0 || kL1 % K_ALIGN != 0 ||
        baseM > 65535 || baseN > 65535 || baseM * baseN * sizeof(float) > l0cBytes) {
        return {};
    }
    const uint64_t mAlign = transA ? 32 : 16;
    const uint64_t nAlign = transB ? 16 : 32;
    const uint64_t splitM[] = {1, 1, 2};
    const uint64_t splitN[] = {1, 2, 1};
    for (uint32_t i = 0; i < 3; ++i) {
        if (baseM % splitM[i] || baseN % splitN[i]) { continue; }
        const uint64_t m = baseM / splitM[i];
        const uint64_t n = baseN / splitN[i];
        if (m % mAlign || n % nAlign || m * n * sizeof(float) > l0cBytes / 2) { continue; }
        uint64_t k = std::min({l0aBytes / (2 * m), l0bBytes / (2 * n), std::max(K_ALIGN, kL1 / 2)});
        k = k / K_ALIGN * K_ALIGN;
        while (k && kL1 % k) { k -= K_ALIGN; }
        if (k && k <= 65535 && k >= std::min(kL1, uint64_t{256}) / 2) {
            return {static_cast<uint32_t>(m), static_cast<uint32_t>(n), static_cast<uint32_t>(k)};
        }
    }
    return {};
}
} // namespace optiling
