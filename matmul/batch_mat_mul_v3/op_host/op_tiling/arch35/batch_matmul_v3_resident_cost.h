/* Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace optiling {
namespace batch_matmul_v3_advanced {
// Rounded DV120 ND->NZ efficiency trends, not absolute bandwidth. Above
// 64 KiB / 256-byte rows we assume saturation. Source-stride effects and
// pipeline overlap are deliberately not predicted by this host heuristic.
inline double ResidentImportEfficiency(uint64_t bytes, uint64_t rowBytes)
{
    constexpr uint64_t sizes[] = {4096, 8192, 16384, 65536};
    constexpr double narrow[] = {0.30, 0.55, 0.60, 0.60};
    constexpr double wide[] = {0.35, 0.60, 0.90, 1.00};
    double a = narrow[3], b = wide[3];
    if (bytes < sizes[0]) {
        a = narrow[0] * bytes / sizes[0];
        b = wide[0] * bytes / sizes[0];
    } else {
        for (uint32_t i = 1; i < 4; ++i) {
            if (bytes <= sizes[i]) {
                const double w = std::log2(static_cast<double>(bytes) / sizes[i - 1]) /
                                 std::log2(static_cast<double>(sizes[i]) / sizes[i - 1]);
                a = narrow[i - 1] + w * (narrow[i] - narrow[i - 1]);
                b = wide[i - 1] + w * (wide[i] - wide[i - 1]);
                break;
            }
        }
    }
    if (rowBytes < 128) {
        return a * rowBytes / 128;
    }
    return a + (b - a) * std::min(1.0, static_cast<double>(rowBytes - 128) / 128);
}

inline double ResidentImportCost(bool residentA, uint64_t axis, uint64_t fixed, uint64_t k, uint64_t panel, uint64_t kl)
{
    const uint64_t residentBytes = 2 * k * fixed;
    double cost = residentBytes / ResidentImportEfficiency(residentBytes, 2 * (residentA ? k : fixed));
    // Four groups suffice: full/full, MN tail/full, full/K tail, tail/tail.
    const uint64_t ps[] = {panel, axis % panel}, pn[] = {axis / panel, axis % panel != 0};
    const uint64_t ks[] = {kl, k % kl}, kn[] = {k / kl, k % kl != 0};
    for (uint32_t i = 0; i < 2; ++i) {
        for (uint32_t j = 0; j < 2; ++j) {
            if (pn[i] && kn[j]) {
                const uint64_t bytes = 2 * ps[i] * ks[j];
                cost += pn[i] * kn[j] * bytes / ResidentImportEfficiency(bytes, 2 * (residentA ? ps[i] : ks[j]));
            }
        }
    }
    return cost;
}

// Keep complete-panel admission and use its plan as the fallback. Score only the new
// residency mode; legacy broadcast planners and shared ASW helpers are untouched.
inline void ImproveResidentPlan(bool residentA, uint64_t axis, uint64_t fixed, uint64_t k, uint64_t l1,
                                uint64_t l0Stream, uint64_t l0Resident, uint64_t l0c, uint32_t& panelOut,
                                uint32_t& bkOut, uint32_t& klOut)
{
    const double original = ResidentImportCost(residentA, axis, fixed, k, panelOut, klOut);
    // FP16/BF16 NN: B's streamed inner axis is N for A residency;
    // A's streamed inner axis is K for B residency. Only ordinary chunks
    // must be 128-byte aligned; their final effective tails may be shorter.
    const bool originalAligned = residentA ? panelOut % 64 == 0 : klOut % 64 == 0;
    double best = originalAligned ? original : std::numeric_limits<double>::infinity();
    uint64_t bestMmad = UINT64_MAX, bestCopies = UINT64_MAX;
    uint64_t bestDb = 0;
    uint32_t bp = panelOut, bb = bkOut, bl = klOut;
    const uint64_t residentBytes = 2 * k * fixed;
    const uint64_t maxPanel = std::min({axis, uint64_t(4080), l0c / (4 * fixed)}) / 16 * 16;
    for (uint64_t p = 16; p <= maxPanel; p += 16) {
        if (p * fixed < 4096 || (residentA && p % 64 != 0)) {
            continue;
        }
        const uint64_t maxBk = std::min({l0Stream / (4 * p), l0Resident / (4 * fixed), k}) / 16 * 16;
        for (uint64_t bk = 16; bk <= maxBk; bk += 16) {
            for (uint64_t step = 1; step <= 4; ++step) {
                const uint64_t kl = bk * step;
                if ((!residentA && kl % 64 != 0) || kl < 64 || kl > k || 2 * p * kl < 16384 ||
                    2 * residentBytes + 4 * p * kl > l1) {
                    continue;
                }
                const double cost = ResidentImportCost(residentA, axis, fixed, k, p, kl);
                const uint64_t panels = (axis + p - 1) / p;
                const uint64_t mmads = panels * ((k + bk - 1) / bk);
                const uint64_t copies = panels * ((k + kl - 1) / kl);
                const uint64_t db = 8 * p * fixed <= l0c ? 2 : 1;
                const bool tie = std::abs(cost - best) < 1e-6;
                if (cost < best - 1e-6 ||
                    (tie && (mmads < bestMmad ||
                             (mmads == bestMmad && (copies < bestCopies || (copies == bestCopies && db > bestDb)))))) {
                    best = cost;
                    bestMmad = mmads;
                    bestCopies = copies;
                    bestDb = db;
                    bp = p;
                    bb = bk;
                    bl = kl;
                }
            }
        }
    }
    // Never restore an unaligned reference plan, even if the estimated cost
    // is unchanged. If no aligned candidate exists, decline this strategy.
    if (!originalAligned && bestDb == 0) {
        panelOut = bkOut = klOut = 0;
        return;
    }
    // Do not chase sub-1% differences when the reference itself is aligned.
    if (!originalAligned || best < original * 0.99) {
        panelOut = bp;
        bkOut = bb;
        klOut = bl;
    }
}
} // namespace batch_matmul_v3_advanced
} // namespace optiling
