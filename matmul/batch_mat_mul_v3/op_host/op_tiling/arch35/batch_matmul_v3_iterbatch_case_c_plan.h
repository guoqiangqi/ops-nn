/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Strict Case C residency planner from iterbatch_unified_3510_fp16.asc.
// This selects a candidate only; routing must preserve the earlier A/B paths.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>
#include "batch_matmul_v3_iterbatch_case_a_plan.h"
#include "../../../op_kernel/arch35/batch_mat_mul_v3_iterbatch_case_c_tiling_data.h"

namespace optiling {
namespace batch_matmul_v3_advanced {
enum class IterBatchCaseCMode : uint32_t { A_K = 1, B_K = 2, A_PANEL = 3, B_PANEL = 4 };
enum class IterBatchCaseCResident { AUTO, A, B };

struct IterBatchCaseCCapacity {
    uint64_t l1Bytes;
    uint64_t l0ABytes;
    uint64_t l0BBytes;
    uint64_t l0CBytes;
    uint32_t aicNum;
};

// Host plan, not a serialized tiling ABI. GM dimensions remain unpadded.
struct IterBatchCaseCPlan {
    uint32_t batch = 0, m = 0, k = 0, n = 0, blocks = 0;
    IterBatchCaseCMode mode = IterBatchCaseCMode::B_K;
    uint32_t baseM = 0, baseN = 0, baseK = 0, kL1 = 0, panelM = 0, panelN = 0;
    uint32_t aRows = 0, aCols = 0, bRows = 0, bCols = 0, aSlots = 0, bSlots = 0;
    bool residentPrefetch = false, hasTail = false;
};

namespace case_c_detail {
constexpr uint64_t MIN_TILE_BYTES = 16 * 1024;
inline uint32_t CeilDiv(uint32_t x, uint32_t y) { return x / y + (x % y != 0); }
inline uint32_t Align16(uint32_t x) { return CeilDiv(x, 16) * 16; }
inline bool IsAResident(const IterBatchCaseCPlan& t)
{
    return t.mode == IterBatchCaseCMode::A_K || t.mode == IterBatchCaseCMode::A_PANEL;
}
inline uint64_t ABytes(const IterBatchCaseCPlan& t) { return 2ULL * t.aRows * t.aCols; }
inline uint64_t BBytes(const IterBatchCaseCPlan& t) { return 2ULL * t.bRows * t.bCols; }
inline std::vector<uint32_t> Divisors(uint32_t dim, uint32_t cap = 65520)
{
    std::vector<uint32_t> result;
    for (uint32_t v = std::min(dim, cap) / 16 * 16; v >= 16; v -= 16) {
        if (dim % v == 0) {
            result.push_back(v);
        }
    }
    return result;
}
inline std::vector<uint32_t> KPanels(uint32_t dim)
{
    auto values = Divisors(dim);
    // Preserve divisor priority, followed by power-of-two chunks with tails.
    for (uint32_t v = 64; v < dim; v *= 2) {
        if (std::find(values.begin(), values.end(), v) == values.end()) {
            values.push_back(v);
        }
    }
    return values;
}
inline uint32_t BaseK(const IterBatchCaseCPlan& t, const IterBatchCaseCCapacity& caps)
{
    const uint64_t cap = std::min<uint64_t>(
        {caps.l0ABytes / (4ULL * t.baseM), caps.l0BBytes / (4ULL * t.baseN), uint64_t(4080), uint64_t(t.kL1)});
    for (uint32_t v = static_cast<uint32_t>(cap) / 16 * 16; v >= 16; v -= 16) {
        if (t.kL1 % v == 0) {
            return v;
        }
    }
    return 0;
}
inline uint64_t CopyCalls(const IterBatchCaseCPlan& t)
{
    const uint32_t span = IsAResident(t) ? t.n : t.m;
    const uint32_t panel = IsAResident(t) ? t.panelN : t.panelM;
    return 1ULL + uint64_t(CeilDiv(span, panel)) * CeilDiv(t.k, t.kL1);
}
inline bool Better(const IterBatchCaseCPlan& x, const IterBatchCaseCPlan& y)
{
    if (y.baseK == 0) {
        return true;
    }
    if (x.residentPrefetch != y.residentPrefetch) {
        return x.residentPrefetch;
    }
    if (CopyCalls(x) != CopyCalls(y)) {
        return CopyCalls(x) < CopyCalls(y);
    }
    const uint64_t ax = uint64_t(x.baseM) * x.baseN, ay = uint64_t(y.baseM) * y.baseN;
    if (ax != ay) {
        return ax > ay;
    }
    if (x.baseK != y.baseK) {
        return x.baseK > y.baseK;
    }
    return x.kL1 > y.kL1;
}
inline bool PaperGate(const IterBatchCaseCPlan& t, bool ar, uint64_t budget, const std::vector<uint32_t>& kPanels)
{
    const uint64_t resident = 2ULL * t.k * (ar ? t.m : t.n);
    for (uint32_t kl : kPanels) {
        if (kl >= t.k || kl < 64) {
            continue;
        }
        const uint64_t stream = 2ULL * kl * (ar ? t.n : t.m);
        if (resident >= MIN_TILE_BYTES && stream >= MIN_TILE_BYTES && 2 * (ar ? t.n : kl) >= 128 &&
            resident + 2 * stream <= budget) {
            return true;
        }
    }
    return false;
}
inline bool SetBuffers(IterBatchCaseCPlan& t, bool ar, uint32_t batchSlots, uint64_t budget)
{
    const uint64_t resident = ar ? ABytes(t) : BBytes(t);
    const uint64_t stream = ar ? BBytes(t) : ABytes(t);
    if (resident + 2 * stream > budget) {
        return false;
    }
    // The strict per-batch budget already guarantees room for these slots.
    t.aSlots = ar ? batchSlots : 2;
    t.bSlots = ar ? 2 : batchSlots;
    t.residentPrefetch = batchSlots == 2;
    return true;
}
} // namespace case_c_detail

inline bool SelectIterBatchCaseCPlan(uint64_t batch, uint64_t m, uint64_t k, uint64_t n,
                                     const IterBatchCaseCCapacity& caps, IterBatchCaseCPlan& out,
                                     IterBatchCaseCResident resident = IterBatchCaseCResident::AUTO)
{
    using namespace case_c_detail;
    out = {};
    if (batch == 0 || batch > UINT32_MAX || caps.aicNum == 0 || m == 0 || k == 0 || n == 0 || m > 65520 || k > 65520 ||
        n > 65520) {
        return false;
    }
    IterBatchCaseCPlan seed;
    seed.batch = static_cast<uint32_t>(batch);
    seed.m = Align16(static_cast<uint32_t>(m));
    seed.k = Align16(static_cast<uint32_t>(k));
    seed.n = Align16(static_cast<uint32_t>(n));
    seed.blocks = std::min(seed.batch, caps.aicNum);
    const uint32_t batchSlots = std::min(CeilDiv(seed.batch, seed.blocks), 2U);
    const uint64_t budget = caps.l1Bytes / batchSlots;
    const auto kPanels = KPanels(seed.k);
    IterBatchCaseCPlan best;
    for (bool ar : {false, true}) {
        if ((resident == IterBatchCaseCResident::A && !ar) || (resident == IterBatchCaseCResident::B && ar) ||
            !PaperGate(seed, ar, budget, kPanels)) {
            continue;
        }
        const uint32_t streamDim = ar ? seed.n : seed.m;
        const uint32_t residentDim = ar ? seed.m : seed.n;
        // K-stream keeps the entire resident output dimension in each L0C tile.
        if (residentDim <= 4080) {
            for (uint32_t panel : Divisors(streamDim, 4080)) {
                auto t = seed;
                t.mode = ar ? IterBatchCaseCMode::A_K : IterBatchCaseCMode::B_K;
                t.baseM = t.panelM = ar ? seed.m : panel;
                t.baseN = t.panelN = ar ? panel : seed.n;
                if (8ULL * t.baseM * t.baseN > caps.l0CBytes) {
                    continue;
                }
                for (uint32_t kl : kPanels) {
                    if (kl >= seed.k || kl < 64) {
                        continue;
                    }
                    t.kL1 = kl;
                    t.aRows = t.baseM;
                    t.aCols = ar ? seed.k : kl;
                    t.bRows = ar ? kl : seed.k;
                    t.bCols = t.baseN;
                    if ((ar ? BBytes(t) : ABytes(t)) < MIN_TILE_BYTES || 2 * (ar ? panel : kl) < 128 ||
                        !SetBuffers(t, ar, batchSlots, budget)) {
                        continue;
                    }
                    t.baseK = BaseK(t, caps);
                    if (t.baseK != 0 && Better(t, best)) {
                        best = t;
                    }
                }
            }
        }
        // Full-K panels can reuse each stream import across several M/N tiles.
        for (uint32_t panel : Divisors(streamDim)) {
            auto t = seed;
            t.mode = ar ? IterBatchCaseCMode::A_PANEL : IterBatchCaseCMode::B_PANEL;
            t.kL1 = seed.k;
            t.panelM = t.aRows = ar ? seed.m : panel;
            t.panelN = t.bCols = ar ? panel : seed.n;
            t.aCols = t.bRows = seed.k;
            if ((ar ? BBytes(t) : ABytes(t)) < MIN_TILE_BYTES || (ar && panel < 64) ||
                !SetBuffers(t, ar, batchSlots, budget)) {
                continue;
            }
            IterBatchCaseATile tile;
            if (!SelectIterBatchCaseATile(t.panelM, t.panelN, t.kL1, caps.l0ABytes, caps.l0BBytes, caps.l0CBytes / 2,
                                          tile)) {
                continue;
            }
            t.baseM = tile.baseM;
            t.baseN = tile.baseN;
            t.baseK = tile.baseK;
            if (Better(t, best)) {
                best = t;
            }
        }
    }
    if (best.baseK == 0) {
        return false;
    }
    best.m = static_cast<uint32_t>(m);
    best.k = static_cast<uint32_t>(k);
    best.n = static_cast<uint32_t>(n);
    best.hasTail = best.m % best.baseM || best.n % best.baseN || best.k % best.baseK || best.k % best.kL1 ||
                   best.panelM % best.baseM || best.panelN % best.baseN || best.kL1 % best.baseK;
    out = best;
    return true;
}
inline BatchMatMulV3IterBatchCaseCTilingData ToIterBatchCaseCTiling(const IterBatchCaseCPlan& plan)
{
    BatchMatMulV3IterBatchCaseCTilingData data;
    data.batch = plan.batch;
    data.m = plan.m;
    data.k = plan.k;
    data.n = plan.n;
    data.blocks = plan.blocks;
    data.mode = static_cast<uint32_t>(plan.mode);
    data.baseM = plan.baseM;
    data.baseN = plan.baseN;
    data.baseK = plan.baseK;
    data.kL1 = plan.kL1;
    data.panelM = plan.panelM;
    data.panelN = plan.panelN;
    data.aRows = plan.aRows;
    data.aCols = plan.aCols;
    data.bRows = plan.bRows;
    data.bCols = plan.bCols;
    data.aSlots = plan.aSlots;
    data.bSlots = plan.bSlots;
    data.residentPrefetch = plan.residentPrefetch;
    data.hasTail = plan.hasTail;
    // Match the reference's Case C L2 policy: keep both inputs cached.
    return data;
}
} // namespace batch_matmul_v3_advanced
} // namespace optiling
