/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_backprop_input_v2_polyphase_tiling_full_tap.cpp
 * \brief Polyphase full tap tiling.
 */

#include "conv3d_backprop_input_v2_polyphase_tiling_common.h"

namespace Ops {
namespace NN {
namespace Conv {
namespace Polyphase {

bool AivFits(uint64_t stride, uint64_t outputM, bool dense, const Resources& resources)
{
    const uint64_t phase = stride * CUBE_BLOCK * outputM;
    const uint64_t row = stride * outputM;
    const uint64_t stored = Ops::Base::CeilAlign<uint64_t>(
        row, stride == INTERLEAVE_STRIDE ? static_cast<uint64_t>(CUBE_BLOCK) : VECTOR_BYTES / BF16_BYTES);
    if (row > UINT16_MAX || phase > UINT16_MAX) {
        return false;
    }
    uint64_t bytes = phase * (dense ? sizeof(float) : sizeof(uint16_t));
    if (dense) {
        bytes += phase * sizeof(uint16_t);
    }
    bytes += CUBE_BLOCK * stored * sizeof(uint16_t);
    bytes += dense ? CUBE_BLOCK * sizeof(float) : 0U;
    bytes += stride == INTERLEAVE_STRIDE ? 0U :
                                           Ops::Base::CeilAlign<uint64_t>(stored * sizeof(uint16_t), DATA_BLOCK_BYTES);
    return Ops::Base::CeilAlign<uint64_t>(bytes, DATA_BLOCK_BYTES) <= resources.ub / DOUBLE_BUFFER;
}

bool OriginalFits(const Conv3dBpInputV2RunInfo& run, const Resources& resources, bool dense, uint8_t residency,
                  uint64_t baseM, uint64_t baseK, uint64_t stripe)
{
    const uint64_t q = run.kernel_w / run.stride_w;
    const uint64_t alignedCout = dense ? run.dedy_cout : CUBE_BLOCK;
    const uint64_t l0K = dense ? baseK / q : baseK;
    if (q == 0U || baseM == 0U || baseK == 0U || l0K == 0U || stripe == 0U) {
        return false;
    }
    const uint64_t a1 = Ops::Base::CeilAlign<uint64_t>(alignedCout * (stripe + q - 1U) * sizeof(uint16_t),
                                                       static_cast<uint64_t>(DATA_BLOCK_BYTES));
    const uint64_t phaseB1 = CUBE_BLOCK * alignedCout * q * sizeof(uint16_t);
    const uint64_t resident = residency == ALL_PHASES ? run.stride_w : 1U;
    const uint64_t l1 = a1 + DOUBLE_BUFFER * phaseB1 * resident;
    if (l1 > resources.l1) {
        return false;
    }
    const uint64_t l0a = Ops::Base::CeilAlign<uint64_t>(baseM * l0K * sizeof(uint16_t), L0_AB_ALIGN);
    const uint64_t l0b = Ops::Base::CeilAlign<uint64_t>(CUBE_BLOCK * l0K * sizeof(uint16_t), L0_AB_ALIGN);
    const uint64_t l0c = Ops::Base::CeilAlign<uint64_t>(baseM * CUBE_BLOCK * sizeof(float), L0_C_ALIGN);
    const uint64_t aiv1 = dense ? phaseB1 : FILTER_PACK_BUFFERS * phaseB1 + VECTOR_BYTES;
    const uint64_t outputM = residency == ALL_PHASES ? baseM : stripe;
    return DOUBLE_BUFFER * l0a <= resources.l0a && DOUBLE_BUFFER * l0b <= resources.l0b && l0c <= resources.l0c &&
           aiv1 <= resources.ub && AivFits(run.stride_w, outputM, dense, resources);
}

struct OriginalSearch {
    const Conv3dBpInputV2RunInfo& run;
    const Resources& resources;
    bool dense;
    bool found = false;
    std::array<uint64_t, ORIGINAL_RANK_SIZE> best{};
    Plan plan{};
};

void SetOriginalPlan(uint64_t baseM, uint64_t baseK, uint64_t stripe, uint64_t mDim, uint64_t nDim, uint64_t cores,
                     uint8_t residency, Plan& plan)
{
    plan = {};
    plan.baseM = baseM;
    plan.baseK = baseK;
    plan.singleCoreM = stripe;
    plan.mDim = mDim;
    plan.nDim = nDim;
    plan.coreNum = cores;
    plan.residency = residency;
}

void RankOriginalTile(OriginalSearch& search, uint8_t residency, uint64_t baseM, uint64_t baseK, uint64_t stripe)
{
    const auto& run = search.run;
    const auto& resources = search.resources;
    const bool dense = search.dense;
    const uint64_t q = run.kernel_w / run.stride_w;
    const uint64_t alignedCout = dense ? run.dedy_cout : CUBE_BLOCK;
    const uint64_t fullK = alignedCout * q;
    const uint64_t outputTiles = dense ? run.dedx_cin : run.groups;
    const uint64_t nDim = Ops::Base::CeilDiv(outputTiles, static_cast<uint64_t>(CUBE_BLOCK));
    const uint64_t width = run.dedy_w + q - 1U;
    const uint64_t available = resources.cores;
    const uint64_t mDim = Ops::Base::CeilDiv(width, stripe);
    const uint64_t workPerBatch = nDim * mDim;
    if (workPerBatch == 0U || workPerBatch > UINT32_MAX ||
        static_cast<uint64_t>(run.batch_n) > UINT32_MAX / workPerBatch) {
        return;
    }
    const uint64_t work = static_cast<uint64_t>(run.batch_n) * workPerBatch;
    const uint64_t cores = std::min(work, available);
    const uint64_t waves = Ops::Base::CeilDiv(work, available);
    const uint64_t slots = waves * available;
    const uint64_t filterBytes = work * run.stride_w * CUBE_BLOCK * q * sizeof(uint16_t);
    const uint64_t inputBytes = work * alignedCout * (stripe + q - 1U) * sizeof(uint16_t);
    const uint64_t overlapBytes = work * alignedCout * (q - 1U) * sizeof(uint16_t);
    const uint64_t innerTiles = work * Ops::Base::CeilDiv(stripe, baseM);
    const uint64_t innerOps = innerTiles * run.stride_w * Ops::Base::CeilDiv(fullK, baseK);
    const std::array<uint64_t, ORIGINAL_RANK_SIZE> score{waves,
                                                         slots - work,
                                                         innerOps,
                                                         innerTiles * run.stride_w,
                                                         filterBytes,
                                                         inputBytes,
                                                         overlapBytes,
                                                         nDim * CUBE_BLOCK - outputTiles,
                                                         mDim * stripe - width,
                                                         static_cast<uint64_t>(residency == ONE_PHASE),
                                                         UINT64_MAX - baseK,
                                                         UINT64_MAX - baseM};
    if (!search.found || score < search.best) {
        search.found = true;
        search.best = score;
        SetOriginalPlan(baseM, baseK, stripe, mDim, nDim, cores, residency, search.plan);
    }
}

void SearchOriginalStripes(OriginalSearch& search, uint8_t residency, uint64_t baseM, uint64_t baseK,
                           uint64_t stripeEnd)
{
    for (uint64_t stripe = baseM; stripe <= stripeEnd; stripe += baseM) {
        if (!OriginalFits(search.run, search.resources, search.dense, residency, baseM, baseK, stripe)) {
            break;
        }
        RankOriginalTile(search, residency, baseM, baseK, stripe);
    }
}

bool BuildOriginal(const Conv3dBpInputV2RunInfo& run, const Resources& resources, bool dense, Plan& plan)
{
    const uint64_t q = run.kernel_w / run.stride_w;
    const uint64_t alignedCout = dense ? run.dedy_cout : CUBE_BLOCK;
    const uint64_t fullK = alignedCout * q;
    const uint64_t kStep = q * CUBE_BLOCK;
    const uint64_t outputTiles = dense ? run.dedx_cin : run.groups;
    const uint64_t nDim = Ops::Base::CeilDiv(outputTiles, static_cast<uint64_t>(CUBE_BLOCK));
    const uint64_t width = run.dedy_w + q - 1U;
    const uint64_t available = resources.cores;
    if (q == 0U || fullK > MAX_MMAD_K || fullK > UINT16_MAX || nDim == 0U || available == 0U) {
        return false;
    }
    OriginalSearch search{run, resources, dense};
    for (uint8_t residency : {ALL_PHASES, ONE_PHASE}) {
        for (uint64_t baseM = MAX_BASE_M; baseM >= CUBE_BLOCK; baseM -= CUBE_BLOCK) {
            const uint64_t shapeEnd = Ops::Base::CeilAlign<uint64_t>(width, baseM);
            if (q - 1U > MAX_LOAD_WIDTH) {
                continue;
            }
            const uint64_t fieldEnd = (MAX_LOAD_WIDTH - (q - 1U)) / baseM * baseM;
            if (std::min(shapeEnd, fieldEnd) / baseM > MAX_LOAD_WIDTH / CUBE_BLOCK) {
                return false;
            }
            for (uint64_t baseK = kStep; baseK <= fullK; baseK += kStep) {
                SearchOriginalStripes(search, residency, baseM, baseK, std::min(shapeEnd, fieldEnd));
            }
        }
    }
    plan = search.plan;
    return search.found && SetSegments(fullK, plan.baseK, plan);
}

namespace {
struct TransposeCoreCost {
    uint64_t mmads = 0U;
    uint64_t l0bCalls = 0U;
    uint64_t fixpipes = 0U;
    uint64_t macBlocks = 0U;
    uint64_t transferBytes = 0U;
};

uint64_t CountTransposeSpatialTails(uint64_t repeats, uint64_t mDim, uint64_t cores, uint64_t core)
{
    uint64_t tails = 0U;
    for (uint64_t j = 0U; j < std::min(repeats, cores); ++j) {
        if ((mDim - 1U + j * mDim) % cores == core) {
            tails += 1U + (repeats - 1U - j) / cores;
        }
    }
    return tails;
}

TransposeCoreCost GetTransposeCoreCost(const Conv3dBpInputV2RunInfo& run, uint64_t baseM, uint64_t baseK,
                                       uint64_t stripe, uint64_t tailWidth, uint64_t count, uint64_t tails)
{
    const uint64_t q = run.kernel_w / run.stride_w;
    const uint64_t channels = run.dedy_cout;
    const uint64_t inner = (count - tails) * (stripe / baseM) + tails * Ops::Base::CeilDiv(tailWidth, baseM);
    const uint64_t rows = (count - tails) * (stripe / CUBE_BLOCK) +
                          tails * Ops::Base::CeilDiv(tailWidth, static_cast<uint64_t>(CUBE_BLOCK));
    TransposeCoreCost cost;
    cost.fixpipes = inner * run.stride_w;
    cost.mmads = cost.fixpipes * q * Ops::Base::CeilDiv(channels, baseK / q);
    cost.l0bCalls = cost.fixpipes * q * (channels / CUBE_BLOCK);
    cost.macBlocks = rows * run.stride_w * q * (channels / CUBE_BLOCK);
    cost.transferBytes = (rows * CUBE_BLOCK + count * (q - 1U)) * channels * BF16_BYTES +
                         count * run.stride_w * CUBE_BLOCK * channels * q * BF16_BYTES;
    return cost;
}

void RankTransposeDenseTile(OriginalSearch& search, uint64_t baseM, uint64_t baseK, uint64_t stripe)
{
    const auto& run = search.run;
    const uint64_t q = run.kernel_w / run.stride_w;
    const uint64_t width = run.dedy_w + q - 1U;
    const uint64_t nDim = Ops::Base::CeilDiv<uint64_t>(run.dedx_cin, CUBE_BLOCK);
    const uint64_t mDim = Ops::Base::CeilDiv(width, stripe);
    const uint64_t workPerBatch = nDim * mDim;
    if (workPerBatch == 0U || workPerBatch > UINT32_MAX ||
        static_cast<uint64_t>(run.batch_n) > UINT32_MAX / workPerBatch) {
        return;
    }
    const uint64_t work = static_cast<uint64_t>(run.batch_n) * workPerBatch;
    const uint64_t cores = std::min(work, search.resources.cores);
    const uint64_t waves = Ops::Base::CeilDiv(work, search.resources.cores);
    const uint64_t repeats = static_cast<uint64_t>(run.batch_n) * nDim;
    const uint64_t tailWidth = width - (mDim - 1U) * stripe;
    TransposeCoreCost peak;
    uint64_t totalMmads = 0U;
    for (uint64_t core = 0U; core < cores; ++core) {
        const uint64_t count = 1U + (work - 1U - core) / cores;
        const uint64_t tails = CountTransposeSpatialTails(repeats, mDim, cores, core);
        const auto cost = GetTransposeCoreCost(run, baseM, baseK, stripe, tailWidth, count, tails);
        peak.mmads = std::max(peak.mmads, cost.mmads);
        peak.l0bCalls = std::max(peak.l0bCalls, cost.l0bCalls);
        peak.fixpipes = std::max(peak.fixpipes, cost.fixpipes);
        peak.macBlocks = std::max(peak.macBlocks, cost.macBlocks);
        peak.transferBytes = std::max(peak.transferBytes, cost.transferBytes);
        totalMmads += cost.mmads;
    }
    const std::array<uint64_t, ORIGINAL_RANK_SIZE> score{waves,
                                                         peak.mmads,
                                                         peak.l0bCalls,
                                                         peak.fixpipes,
                                                         peak.macBlocks,
                                                         peak.transferBytes,
                                                         work * run.stride_w,
                                                         totalMmads,
                                                         waves * search.resources.cores - work,
                                                         mDim * stripe - width,
                                                         UINT64_MAX - baseK,
                                                         UINT64_MAX - baseM};
    if (!search.found || score < search.best) {
        search.found = true;
        search.best = score;
        SetOriginalPlan(baseM, baseK, stripe, mDim, nDim, cores, ONE_PHASE, search.plan);
    }
}

void SearchTransposeDenseStripes(OriginalSearch& search, uint64_t baseM, uint64_t baseK, uint64_t stripeEnd)
{
    for (uint64_t stripe = baseM; stripe <= stripeEnd; stripe += baseM) {
        if (!OriginalFits(search.run, search.resources, search.dense, ONE_PHASE, baseM, baseK, stripe)) {
            break;
        }
        RankTransposeDenseTile(search, baseM, baseK, stripe);
    }
}
} // namespace

bool BuildTransposeOnePhase(const Conv3dBpInputV2RunInfo& run, const Resources& resources, bool dense, Plan& plan)
{
    const uint64_t q = run.kernel_w / run.stride_w;
    const uint64_t alignedCout = dense ? run.dedy_cout : CUBE_BLOCK;
    const uint64_t fullK = alignedCout * q;
    const uint64_t kStep = q * CUBE_BLOCK;
    const uint64_t outputTiles = dense ? run.dedx_cin : run.groups;
    const uint64_t nDim = Ops::Base::CeilDiv(outputTiles, static_cast<uint64_t>(CUBE_BLOCK));
    const uint64_t width = run.dedy_w + q - 1U;
    const uint64_t available = resources.cores;
    if (q == 0U || fullK > MAX_MMAD_K || fullK > UINT16_MAX || nDim == 0U || available == 0U) {
        return false;
    }
    OriginalSearch search{run, resources, dense};
    for (uint64_t baseM = MAX_BASE_M; baseM >= CUBE_BLOCK; baseM -= CUBE_BLOCK) {
        const uint64_t shapeEnd = Ops::Base::CeilAlign<uint64_t>(width, baseM);
        if (q - 1U > MAX_LOAD_WIDTH) {
            continue;
        }
        const uint64_t fieldEnd = (MAX_LOAD_WIDTH - (q - 1U)) / baseM * baseM;
        if (std::min(shapeEnd, fieldEnd) / baseM > MAX_LOAD_WIDTH / CUBE_BLOCK) {
            return false;
        }
        for (uint64_t baseK = kStep; baseK <= fullK; baseK += kStep) {
            if (dense) {
                SearchTransposeDenseStripes(search, baseM, baseK, std::min(shapeEnd, fieldEnd));
            } else {
                SearchOriginalStripes(search, ONE_PHASE, baseM, baseK, std::min(shapeEnd, fieldEnd));
            }
        }
    }
    plan = search.plan;
    return search.found && SetSegments(fullK, plan.baseK, plan);
}

} // namespace Polyphase
} // namespace Conv
} // namespace NN
} // namespace Ops
