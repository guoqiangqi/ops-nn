// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once
#include <cstdint>

namespace GMSQ {
struct CompactMxPlan {
    uint16_t baseM{128};
    uint16_t mainN{192};
    uint64_t mainCount{0};
    uint16_t tailN{0};
    uint16_t tailCount{0};
};

// Fusion schedules paired H=N/2 tiles ACROSS experts. For small-M workloads
// with enough global tasks, filling every core separately for every expert
// fragments H into N96 and repeats the UB handoff unnecessarily.
// Keep the established large-M/small-task policy untouched.
inline bool TryCompactMxPlan(uint64_t totalM, uint64_t experts, uint64_t outputN,
                              uint32_t cores, CompactMxPlan& plan, uint16_t tileN = 192)
{
    if (experts == 0 || cores == 0 || totalM < experts || tileN < 64 || tileN > 256 || tileN % 64 != 0 ||
        outputN < tileN || outputN % 32 != 0 ||
        (totalM - 1) / experts >= 128) {
        return false;
    }
    const uint64_t blocks = outputN / tileN + (outputN % tileN != 0);
    if (blocks > 255 || blocks < cores / experts + (cores % experts != 0)) {
        return false;
    }
    plan = CompactMxPlan{};
    plan.mainN = tileN;
    plan.mainCount = outputN / tileN;
    plan.tailN = static_cast<uint16_t>(outputN % tileN);
    plan.tailCount = plan.tailN != 0 ? 1 : 0;
    return true;
}
} // namespace GMSQ
