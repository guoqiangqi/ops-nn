/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file gemm_syrk_base_tiling.cpp
 * \brief GemmSyrk base tiling template: the BatchMatMulV3 ASW basic tiling
 * computation followed by the syrk-specific symmetric square clamps, both in
 * DoOpTiling.
 */

#include "gemm_syrk_base_tiling.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "gemm_syrk_tiling_key.h"
#include "gemm_syrk_tiling_strategy.h"
#include "matmul/common/op_host/math_util_nn.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"

namespace {
constexpr size_t ATTR_TRANSPOSE_X_IDX = 2;

// ===== Syrk block-cost model constants (calibrated on Ascend 950) =====
// All k-proportional terms are expressed per k-element and scaled by 32 to
// stay in uint64 cycles:
//   cube term:  one 16x16 fractal pair over k elems = 256*k MACs; at the
//               achieved ~8192 MAC/cyc this costs k/32 cycles per unit.
//   fetch term: one padded L1 image row over k elems = 2*k bytes; at the
//               ~64B/cyc MTE2 rate this also costs k/32 cycles per row.
// The two rates coincide, so the per-slot serial time is max(units, rows)*k
// with L1 double buffering overlapping the two pipelines.
constexpr uint64_t SYRK_COST_SCALE = 32UL;        // cycle scale (k/32 per unit/row)
constexpr uint64_t SYRK_FETCH_FIX_CYC = 512UL;    // per GM->L1 nd2nz descriptor, per k-chunk
constexpr uint64_t SYRK_SLOT_FIX_CYC = 6000UL;    // per slot: dual fixpipe + transpose + handshake
constexpr uint64_t SYRK_WAVE_PENALTY_PCT = 15UL;  // multi-wave tail-imbalance premium (percent)

// Largest-processing-time-first greedy schedule of slot costs onto cores:
// returns the max per-core load (the makespan estimate). Reuses the caller's
// scratch buffer as the core-load heap to stay allocation-free. Only used
// for one-wave candidates (slots <= cores), so the sort stays tiny.
uint64_t SyrkLptMakespan(std::vector<uint64_t>& slotCosts, uint64_t cores, std::vector<uint64_t>& coreLoads)
{
    std::sort(slotCosts.begin(), slotCosts.end(), std::greater<uint64_t>());
    coreLoads.assign(cores, 0UL);
    const auto greater = std::greater<uint64_t>();
    for (const uint64_t cost : slotCosts) {
        std::pop_heap(coreLoads.begin(), coreLoads.end(), greater);
        coreLoads.back() += cost;
        std::push_heap(coreLoads.begin(), coreLoads.end(), greater);
    }
    // greater-comparator heap => front() is the MIN core load; the makespan is the max
    return *std::max_element(coreLoads.begin(), coreLoads.end());
}
} // namespace

namespace optiling {
namespace gemm_syrk {
using namespace strategy;
MM_REGISTER_TILING_TEMPLATE(GemmSyrk, GemmSyrkBaseTiling, DAV_3510, SYRK_BASE);

bool GemmSyrkBaseTiling::IsCapable()
{
    if (compileInfo_.aicNum == 0UL || compileInfo_.aivNum != compileInfo_.aicNum * NUM_TWO) {
        CUBE_INNER_ERR_REPORT(context_->GetNodeName(),
                              "GemmSyrk requires aicNum:aivNum = 1:2 (MIX), aicNum=%lu, aivNum=%lu",
                              compileInfo_.aicNum, compileInfo_.aivNum);
        return false;
    }
    return true;
}

ge::graphStatus GemmSyrkBaseTiling::DoOpTiling()
{
    const ge::graphStatus ret = BatchMatMulV3AswBasicTiling::DoOpTiling();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    const uint64_t mAlign = ops::CeilAlign(args_.mValue, BASIC_BLOCK_SIZE_16);
    const uint64_t nAlign = ops::CeilAlign(args_.nValue, BASIC_BLOCK_SIZE_16);
    const uint64_t l0cHalfSlotElems = compileInfo_.l0CSize / NUM_TWO / sizeof(float);
    // Largest 16-aligned block whose square fits the L0C half slot, computed
    // directly as max(16, floor16(isqrt(E))): the two conditional corrections
    // around the double sqrt make the floor exact without a search loop.
    uint64_t l0cSqrt = static_cast<uint64_t>(std::sqrt(static_cast<double>(l0cHalfSlotElems)));
    if (l0cSqrt > 0UL && l0cSqrt * l0cSqrt > l0cHalfSlotElems) {
        --l0cSqrt; // sqrt rounded up: step back onto the floor
    }
    if ((l0cSqrt + 1UL) * (l0cSqrt + 1UL) <= l0cHalfSlotElems) {
        ++l0cSqrt; // sqrt rounded down: step up onto the floor
    }
    const uint64_t l0cBlockMax =
        std::max(ops::FloorAlign(l0cSqrt, BASIC_BLOCK_SIZE_16), BASIC_BLOCK_SIZE_16);

    const uint64_t kL1 = std::max<uint64_t>(runInfo_.baseK * runInfo_.stepKa, BASIC_BLOCK_SIZE_16);
    uint64_t l1BlockMax = compileInfo_.l1Size / DB_SIZE / (NUM_TWO * args_.aDtypeSize * kL1);
    l1BlockMax = (l1BlockMax / BASIC_BLOCK_SIZE_16) * BASIC_BLOCK_SIZE_16;
    uint64_t l0BlockMax = compileInfo_.l0ASize / NUM_TWO / args_.aDtypeSize / runInfo_.baseK;
    l0BlockMax = (l0BlockMax / BASIC_BLOCK_SIZE_16) * BASIC_BLOCK_SIZE_16;

    const uint64_t hardCap = std::min({mAlign, nAlign, l0cBlockMax, l1BlockMax, l0BlockMax});
    const uint64_t coreBudget = std::min<uint64_t>(runInfo_.usedCoreNum, compileInfo_.aicNum);
    const uint64_t kL1Max = runInfo_.baseK * std::min<uint64_t>({runInfo_.stepKa, runInfo_.stepKb, 4UL});
    const uint64_t kIters = ops::CeilDiv(args_.kValue, std::max<uint64_t>(kL1Max, 1UL));
    const uint64_t batchCnt = (args_.batchInfo == nullptr) ? 1UL : std::max<uint64_t>(args_.batchInfo->batchC, 1UL);
    uint64_t bestCost = UINT64_MAX;
    uint64_t bestBlock = BASIC_BLOCK_SIZE_16;
    bool haveOneWave = false;
    // Reused scratch buffers: the aggregated tiling library executes this
    // tiling multiple times per aclnn call (no host-side tiling cache), so
    // the scan must stay allocation-free and O(candidates * nB) after the
    // first call -- multi-wave and wide one-wave candidates use closed-form
    // slot-cost sums, and only narrow one-wave candidates run the exact LPT.
    thread_local std::vector<uint64_t> fractBuf;
    thread_local std::vector<uint64_t> slotCostBuf;
    thread_local std::vector<uint64_t> coreLoadBuf;
    for (uint64_t cand = BASIC_BLOCK_SIZE_16; cand <= hardCap; cand += BASIC_BLOCK_SIZE_16) {
        const uint64_t nB = ops::CeilDiv(args_.mValue, cand);
        const uint64_t slotsPerBatch = nB * (nB + 1UL) / NUM_TWO;
        const uint64_t slots = slotsPerBatch * batchCnt;
        const bool oneWave = slots <= coreBudget;
        if (haveOneWave && !oneWave) {
            // A one-wave candidate already exists: multi-wave candidates pay
            // the imbalance premium and only matter when no one-wave block
            // fits (m beyond one wave of the hard caps) -- skip them.
            continue;
        }
        fractBuf.assign(nB, 0UL);
        uint64_t sumU = 0UL;
        uint64_t sumU2 = 0UL;
        for (uint64_t r = 0UL; r < nB; ++r) {
            const uint64_t rows = std::min(cand, args_.mValue - r * cand);
            fractBuf[r] = ops::CeilDiv(rows, BASIC_BLOCK_SIZE_16);
            sumU += fractBuf[r];
            sumU2 += fractBuf[r] * fractBuf[r];
        }
        // Closed-form totals over the upper triangle (u_r = ceil16 rows):
        //   totalUnits  = ((sumU^2 + sumU2) / 2)
        //   totalFetch  = 16 * (nB * sumU + (sumU^2 - sumU2) / 2)
        //     (each diagonal fetches its own block once, each off-diagonal
        //      slot fetches BOTH sides)
        //   totalFetchOps = diagSlots + 2 * offSlots descriptors
        //   heaviest slot = (0, 0): units u_0^2, fetch 2 * 16 * u_0
        const uint64_t offSlots = slotsPerBatch - nB;
        const uint64_t totalUnits = (sumU * sumU + sumU2) / NUM_TWO;
        const uint64_t totalFetchRows =
            BASIC_BLOCK_SIZE_16 * (nB * sumU + (sumU * sumU - sumU2) / NUM_TWO);
        const uint64_t totalFetchOps = (nB + NUM_TWO * offSlots) * batchCnt;
        const uint64_t totalFixed = totalFetchOps * SYRK_FETCH_FIX_CYC * kIters + slots * SYRK_SLOT_FIX_CYC;
        const uint64_t totalCost = std::max(totalUnits, totalFetchRows) * args_.kValue +
            totalFixed * SYRK_COST_SCALE;
        const uint64_t maxSlotUnits = fractBuf[0] * fractBuf[0];
        const uint64_t maxSlotFetch = BASIC_BLOCK_SIZE_16 * NUM_TWO * fractBuf[0];
        const uint64_t maxSlotFixed = ((nB == 1UL) ? 1UL : NUM_TWO) * SYRK_FETCH_FIX_CYC * kIters +
            SYRK_SLOT_FIX_CYC;
        const uint64_t maxSlotCost = std::max(maxSlotUnits, maxSlotFetch) * args_.kValue +
            maxSlotFixed * SYRK_COST_SCALE;
        uint64_t cost;
        if (oneWave && slots <= 32UL) {
            // narrow one-wave candidate: exact LPT (sorts <= 32 entries)
            haveOneWave = true;
            slotCostBuf.clear();
            slotCostBuf.reserve(slots);
            for (uint64_t b = 0UL; b < batchCnt; ++b) {
                for (uint64_t i = 0UL; i < nB; ++i) {
                    for (uint64_t j = i; j < nB; ++j) {
                        const uint64_t units = fractBuf[i] * fractBuf[j];
                        const uint64_t fetchRows = BASIC_BLOCK_SIZE_16 * fractBuf[i] +
                            (i == j ? 0UL : BASIC_BLOCK_SIZE_16 * fractBuf[j]);
                        const uint64_t nFetch = (i == j) ? 1UL : NUM_TWO;
                        slotCostBuf.push_back(std::max(units, fetchRows) * args_.kValue +
                            (nFetch * SYRK_FETCH_FIX_CYC * kIters + SYRK_SLOT_FIX_CYC) * SYRK_COST_SCALE);
                    }
                }
            }
            const uint64_t cores = std::min<uint64_t>(coreBudget, slots);
            cost = SyrkLptMakespan(slotCostBuf, cores, coreLoadBuf);
        } else {
            // wide one-wave or multi-wave: with slots approaching (or past)
            // the core count, LPT approaches max(heaviest slot, total/cores)
            haveOneWave = haveOneWave || oneWave;
            cost = std::max(maxSlotCost, totalCost / std::max<uint64_t>(coreBudget, 1UL));
            if (!oneWave) {
                cost += cost * SYRK_WAVE_PENALTY_PCT / 100UL;
            }
        }
        // Strictly cheaper wins; ties resolve to the larger block (fewer
        // slots, less GM re-streaming and epilogue overhead).
        if (cost < bestCost || (cost == bestCost && cand > bestBlock)) {
            bestCost = cost;
            bestBlock = cand;
        }
    }
    const uint64_t syrkBase = std::max(bestBlock, BASIC_BLOCK_SIZE_16);
    OP_LOGI("GemmSyrk",
            "syrk clamp inputs: baseM=%lu baseN=%lu stepM=%lu stepN=%lu baseK=%lu kL1=%lu l0cBlockMax=%lu "
            "l1BlockMax=%lu l0BlockMax=%lu coreBudget=%lu kIters=%lu -> baseBlock=%lu cost=%lu",
            runInfo_.baseM, runInfo_.baseN, runInfo_.stepM, runInfo_.stepN, runInfo_.baseK, kL1, l0cBlockMax,
            l1BlockMax, l0BlockMax, coreBudget, kIters, syrkBase, bestCost);
    runInfo_.baseM = syrkBase;
    runInfo_.baseN = syrkBase;
    return ge::GRAPH_SUCCESS;
}

uint64_t GemmSyrkBaseTiling::GetTilingKey() const
{
    // Consumed only for the TilingResult and DumpTilingInfo; the
    // GemmSyrkTiling facade computes the authoritative key in its DoTiling.
    const auto* attrs = context_->GetAttrs();
    const auto* transposeX = attrs == nullptr ? nullptr : attrs->GetAttrPointer<bool>(ATTR_TRANSPOSE_X_IDX);
    return GemmSyrkTilingKey().SetTrans(transposeX != nullptr && *transposeX).GetTilingKey();
}

} // namespace gemm_syrk
} // namespace optiling
