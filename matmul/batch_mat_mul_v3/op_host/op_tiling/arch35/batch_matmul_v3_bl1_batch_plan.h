/* Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#pragma once
#include <algorithm>
#include <cstdint>
#include "batch_matmul_v3_resident_cost.h"

namespace optiling {
namespace batch_matmul_v3_advanced {
struct BL1BatchPlan {
    uint32_t panelM = 0;
    uint32_t baseK = 0;
    uint32_t kL1 = 0;
};

// Use complete-panel admission as the fallback, then score full-K and tail
// candidates. Broadcast is handled independently.
inline bool SelectBL1BatchPlan(uint64_t batch, uint64_t m, uint64_t k, uint64_t n, uint64_t cores, uint64_t l1,
                               uint64_t l0a, uint64_t l0b, uint64_t l0c, BL1BatchPlan& result)
{
    result = {};
    if (!cores || batch <= cores || batch > UINT32_MAX || m <= 256 || !k || n < 64 || n > 256 || m > 65520 ||
        k > 65520 || m % 16 || k % 16 || n % 16) {
        return false;
    }
    // Only intercept shapes where ordinary ASW splits M and rereads B.
    const uint64_t resident = 2 * k * n;
    // Match the physical layout: A0 | A1 | B0 | B1. Reserve both
    // resident B slots before budgeting the two streamed A slots.
    if (resident < 16384 || 2 * resident >= l1) {
        return false;
    }
    const uint64_t streamBudget = l1 - 2 * resident;
    uint64_t bestCopies = UINT64_MAX;
    for (uint64_t panel = std::min<uint64_t>(m, 4080) / 16 * 16; panel >= 16; panel -= 16) {
        if (m % panel || panel * n < 4096 || 8 * panel * n > l0c) {
            continue;
        }
        const uint64_t maxKl = std::min(k - 16, streamBudget / (4 * panel));
        for (uint64_t kl = 64; kl <= maxKl; kl += 16) {
            const uint64_t stream = 2 * panel * kl;
            if (k % kl || stream < 16384 || 2 * stream > streamBudget) {
                continue;
            }
            uint64_t bk = std::min({l0a / (4 * panel), l0b / (4 * n), kl, uint64_t(4080)});
            for (bk = bk / 16 * 16; bk >= 16; bk -= 16) {
                if (kl % bk == 0 && kl / bk <= 4) {
                    break;
                }
            }
            if (bk < 16) {
                continue;
            }
            const uint64_t copies = 1 + (m / panel) * (k / kl);
            if (copies < bestCopies ||
                (copies == bestCopies &&
                 (panel > result.panelM ||
                  (panel == result.panelM && (bk > result.baseK || (bk == result.baseK && kl > result.kL1)))))) {
                result = {static_cast<uint32_t>(panel), static_cast<uint32_t>(bk), static_cast<uint32_t>(kl)};
                bestCopies = copies;
            }
        }
    }
    if (result.baseK != 0) {
        ImproveResidentPlan(false, m, n, k, l1, l0a, l0b, l0c, result.panelM, result.baseK, result.kL1);
    }
    return result.baseK != 0;
}
} // namespace batch_matmul_v3_advanced
} // namespace optiling
