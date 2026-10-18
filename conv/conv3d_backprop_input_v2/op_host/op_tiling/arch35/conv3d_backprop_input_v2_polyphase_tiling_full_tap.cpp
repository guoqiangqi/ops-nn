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

uint64_t CoarseUbBytes(uint64_t stride, uint64_t baseM)
{
    // Match PrepareCoarseLayout: coarse uses one AIV0 bank with 32 output channels.
    // FP32 phases, BF16 phases, output, bias and gather indices are simultaneously live.
    constexpr uint64_t channels = COARSE_CHANNELS;
    const uint64_t phaseElements = stride * channels * baseM;
    const uint64_t outputElements = Ops::Base::CeilAlign<uint64_t>(stride * baseM, VECTOR_BYTES / BF16_BYTES);
    uint64_t bytes = Ops::Base::CeilAlign<uint64_t>(phaseElements * sizeof(float), DATA_BLOCK_BYTES);
    bytes += Ops::Base::CeilAlign<uint64_t>(phaseElements * sizeof(uint16_t), DATA_BLOCK_BYTES);
    bytes += Ops::Base::CeilAlign<uint64_t>(channels * outputElements * sizeof(uint16_t), DATA_BLOCK_BYTES);
    bytes += channels * sizeof(float);
    bytes += Ops::Base::CeilAlign<uint64_t>(outputElements * sizeof(uint16_t), DATA_BLOCK_BYTES);
    return Ops::Base::CeilAlign<uint64_t>(bytes, DATA_BLOCK_BYTES);
}

bool BuildCoarse(const Conv3dBpInputV2RunInfo& run, const Resources& resources, Plan& plan)
{
    if (run.dedy_w > COARSE_INPUT_WIDTH_LIMIT || !IsStrictDense(run)) {
        return false;
    }
    const uint64_t q = run.kernel_w / run.stride_w;
    uint64_t baseM = MAX_BASE_M;
    while (baseM != 0U && CoarseUbBytes(run.stride_w, baseM) > resources.ub) {
        baseM -= CUBE_BLOCK;
    }
    if (baseM == 0U) {
        return false;
    }
    const uint64_t baseK = std::min<uint64_t>(MAX_COARSE_BASE_K, run.dedy_cout * q);
    const uint64_t channelTile = baseK / q;
    const uint64_t nDim = Ops::Base::CeilDiv<uint64_t>(run.dedx_cin, COARSE_CHANNELS);
    const uint64_t mDim = Ops::Base::CeilDiv<uint64_t>(run.dedy_w + q - 1U, baseM);
    const uint64_t workPerBatch = nDim * mDim;
    if (workPerBatch == 0U || workPerBatch > UINT32_MAX ||
        static_cast<uint64_t>(run.batch_n) > UINT32_MAX / workPerBatch) {
        return false;
    }
    const uint64_t work = static_cast<uint64_t>(run.batch_n) * workPerBatch;
    const uint64_t a1 = run.dedy_cout * (baseM + q - 1U) * sizeof(uint16_t);
    const uint64_t b1 = channelTile * run.kernel_w * COARSE_CHANNELS * sizeof(uint16_t);
    if (channelTile == 0U || channelTile % CUBE_BLOCK != 0U || a1 + DOUBLE_BUFFER * b1 > resources.l1 ||
        baseM * channelTile * sizeof(uint16_t) > resources.l0a ||
        COARSE_CHANNELS * channelTile * sizeof(uint16_t) > resources.l0b ||
        baseM * COARSE_CHANNELS * sizeof(float) * run.stride_w > resources.l0c) {
        return false;
    }
    plan = {};
    plan.baseM = baseM;
    plan.baseN = COARSE_CHANNELS;
    plan.baseK = baseK;
    plan.singleCoreM = baseM;
    plan.mDim = mDim;
    plan.nDim = nDim;
    plan.coreNum = std::min<uint64_t>(work, resources.cores);
    plan.residency = ONE_PHASE;
    plan.coarse = true;
    return plan.coreNum != 0U && SetSegments(run.dedy_cout * q, baseK, plan);
}

bool MeasurePersistentPlan(const Conv3dBpInputV2RunInfo& run, const Plan& candidate,
                           std::array<uint64_t, METRIC_COUNT>& metrics)
{
    const uint64_t q = run.kernel_w / run.stride_w;
    const uint64_t width = run.dedy_w + q - 1U;
    const uint64_t tasks = static_cast<uint64_t>(run.batch_n) * candidate.nDim * candidate.mDim;
    if (tasks == 0U || tasks > candidate.coreNum || candidate.baseM == 0U || candidate.baseK == 0U ||
        candidate.singleCoreM == 0U) {
        return false;
    }
    metrics = {};
    for (uint64_t task = 0U; task < tasks; ++task) {
        const uint64_t perBatch = candidate.nDim * candidate.mDim;
        const uint64_t remainder = task % perBatch;
        const uint64_t nIndex = remainder / candidate.mDim;
        const uint64_t mIndex = remainder % candidate.mDim;
        const uint64_t u = mIndex * candidate.singleCoreM;
        const uint64_t n = nIndex * CUBE_BLOCK;
        if (u >= width || n >= static_cast<uint64_t>(run.dedx_cin)) {
            return false;
        }
        const uint64_t currentWidth = std::min<uint64_t>(candidate.singleCoreM, width - u);
        const uint64_t currentChannels = std::min<uint64_t>(CUBE_BLOCK, run.dedx_cin - n);
        const uint64_t alignedWidth = Ops::Base::CeilAlign<uint64_t>(currentWidth, CUBE_BLOCK);
        const uint64_t high = std::min<uint64_t>(run.dedy_w, u + alignedWidth);
        const uint64_t low = u > q - 1U ? u - (q - 1U) : 0U;
        const uint64_t validWidth = high > low ? high - low : 0U;
        metrics[MMAD_STEPS] = std::max(
            metrics[MMAD_STEPS],
            Ops::Base::CeilDiv(currentWidth, static_cast<uint64_t>(candidate.baseM)) * run.stride_w *
                Ops::Base::CeilDiv(static_cast<uint64_t>(candidate.fullK), static_cast<uint64_t>(candidate.baseK)));
        metrics[CUBE_WORK] = std::max(metrics[CUBE_WORK],
                                      BF16_BYTES * alignedWidth * CUBE_BLOCK * candidate.fullK * run.stride_w);
        metrics[INPUT_BYTES] = std::max(metrics[INPUT_BYTES], BF16_ROW_BYTES * (candidate.singleCoreM + q - 1U));
        metrics[VALID_INPUT_BYTES] = std::max(metrics[VALID_INPUT_BYTES], BF16_BYTES * currentChannels * validWidth);
    }
    metrics[OVERLAP_BYTES] = tasks * BF16_ROW_BYTES * (q - 1U);
    metrics[FILTER_BYTES] = tasks * run.stride_w * CUBE_BLOCK * candidate.fullK * BF16_BYTES;
    metrics[TASKS] = tasks;
    return true;
}

Plan MakePersistentPlan(const Plan& reference, uint64_t baseM, uint64_t stripe, uint64_t mDim, uint64_t tasks)
{
    Plan candidate = reference;
    candidate.baseM = baseM;
    candidate.baseK = reference.fullK;
    candidate.singleCoreM = stripe;
    candidate.mDim = mDim;
    candidate.coreNum = tasks;
    candidate.residency = ALL_PHASES;
    SetSegments(candidate.fullK, candidate.baseK, candidate);
    return candidate;
}

bool RefinePersistentL0(const Conv3dBpInputV2RunInfo& run, const Resources& resources, const Plan& reference,
                        Plan& plan)
{
    const uint64_t work = static_cast<uint64_t>(run.batch_n) * reference.nDim * reference.mDim;
    const uint64_t available = resources.cores;
    if (reference.nDim != PERSISTENT_N_DIM || work == 0U || work > available) {
        return false;
    }
    const uint64_t q = run.kernel_w / run.stride_w;
    const uint64_t width = run.dedy_w + q - 1U;
    std::array<uint64_t, METRIC_COUNT> referenceMetrics{};
    if (!MeasurePersistentPlan(run, reference, referenceMetrics)) {
        return false;
    }
    bool found = false;
    std::array<uint64_t, PERSISTENT_RANK_SIZE> best{};
    for (uint64_t baseM = CUBE_BLOCK; baseM <= MAX_BASE_M; baseM += CUBE_BLOCK) {
        for (uint64_t stripe = baseM; stripe <= MAX_LOAD_WIDTH - q + 1U; stripe += baseM) {
            const uint64_t mDim = Ops::Base::CeilDiv(width, stripe);
            const uint64_t tasks = static_cast<uint64_t>(run.batch_n) * reference.nDim * mDim;
            if (tasks > available || !OriginalFits(run, resources, false, ALL_PHASES, baseM, reference.fullK, stripe)) {
                continue;
            }
            const Plan candidate = MakePersistentPlan(reference, baseM, stripe, mDim, tasks);
            std::array<uint64_t, METRIC_COUNT> metrics{};
            if (!MeasurePersistentPlan(run, candidate, metrics) ||
                REFINE_RATIO_DENOMINATOR * metrics[MMAD_STEPS] >
                    PERSISTENT_MAX_STEPS_NUMERATOR * referenceMetrics[MMAD_STEPS] ||
                REFINE_RATIO_DENOMINATOR * metrics[CUBE_WORK] >
                    REFINE_MAX_OVERHEAD_NUMERATOR * referenceMetrics[CUBE_WORK] ||
                REFINE_RATIO_DENOMINATOR * metrics[INPUT_BYTES] >
                    REFINE_MAX_OVERHEAD_NUMERATOR * referenceMetrics[INPUT_BYTES] ||
                REFINE_RATIO_DENOMINATOR * metrics[VALID_INPUT_BYTES] >
                    REFINE_MAX_OVERHEAD_NUMERATOR * referenceMetrics[VALID_INPUT_BYTES]) {
                continue;
            }
            const std::array<uint64_t, PERSISTENT_RANK_SIZE> rank{
                metrics[MMAD_STEPS],          metrics[CUBE_WORK],    metrics[INPUT_BYTES],
                metrics[OVERLAP_BYTES],       metrics[FILTER_BYTES], metrics[TASKS],
                UINT64_MAX - candidate.baseK, UINT64_MAX - baseM,    stripe};
            if (!found || rank < best) {
                found = true;
                best = rank;
                plan = candidate;
            }
        }
    }
    return found;
}

} // namespace Polyphase
} // namespace Conv
} // namespace NN
} // namespace Ops
