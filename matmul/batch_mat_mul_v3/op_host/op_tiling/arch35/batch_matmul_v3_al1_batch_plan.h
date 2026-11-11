/* Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#pragma once
#include <algorithm>
#include <cstdint>
#include "batch_matmul_v3_resident_cost.h"

namespace optiling {
namespace batch_matmul_v3_advanced {
struct AL1BatchPlan {
    uint32_t panelN = 0;
    uint32_t baseK = 0;
    uint32_t kL1 = 0;
};

// Use complete-panel admission as the fallback, then score full-K and tail
// candidates. Broadcast is handled independently.
inline bool SelectAL1BatchPlan(uint64_t batch, uint64_t m, uint64_t k, uint64_t n, uint64_t cores, uint64_t l1,
                               uint64_t l0a, uint64_t l0b, uint64_t l0c, AL1BatchPlan& result)
{
    result = {};
    if (!cores || batch <= cores || batch > UINT32_MAX || n <= 256 || !k || m < 64 || m > 256 || n > 65520 ||
        k > 65520 || n % 16 || k % 16 || m % 16) {
        return false;
    }
    // Only intercept shapes where ordinary ASW splits N and rereads A.
    const uint64_t resident = 2 * k * m;
    // Match the physical layout: A0 | B0 | B1 | A1. Reserve both
    // resident A slots before budgeting the two streamed B slots.
    if (resident < 16384 || 2 * resident >= l1) {
        return false;
    }
    const uint64_t streamBudget = l1 - 2 * resident;
    uint64_t bestCopies = UINT64_MAX;
    for (uint64_t panel = std::min<uint64_t>(n, 4080) / 16 * 16; panel >= 16; panel -= 16) {
        if (n % panel || panel * m < 4096 || 8 * panel * m > l0c) {
            continue;
        }
        const uint64_t maxKl = std::min(k - 16, streamBudget / (4 * panel));
        for (uint64_t kl = 64; kl <= maxKl; kl += 16) {
            const uint64_t stream = 2 * panel * kl;
            if (k % kl || stream < 16384 || 2 * stream > streamBudget) {
                continue;
            }
            uint64_t bk = std::min({l0b / (4 * panel), l0a / (4 * m), kl, uint64_t(4080)});
            for (bk = bk / 16 * 16; bk >= 16; bk -= 16) {
                if (kl % bk == 0 && kl / bk <= 4) {
                    break;
                }
            }
            if (bk < 16) {
                continue;
            }
            const uint64_t copies = 1 + (n / panel) * (k / kl);
            if (copies < bestCopies ||
                (copies == bestCopies &&
                 (panel > result.panelN ||
                  (panel == result.panelN && (bk > result.baseK || (bk == result.baseK && kl > result.kL1)))))) {
                result = {static_cast<uint32_t>(panel), static_cast<uint32_t>(bk), static_cast<uint32_t>(kl)};
                bestCopies = copies;
            }
        }
    }
    if (result.baseK != 0) {
        ImproveResidentPlan(true, n, m, k, l1, l0b, l0a, l0c, result.panelN, result.baseK, result.kL1);
    }
    return result.baseK != 0;
}
} // namespace batch_matmul_v3_advanced
} // namespace optiling
