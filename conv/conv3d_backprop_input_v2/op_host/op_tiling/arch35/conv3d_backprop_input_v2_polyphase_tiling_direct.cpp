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
 * \file conv3d_backprop_input_v2_polyphase_tiling_direct.cpp
 * \brief Polyphase direct tiling.
 */

#include "conv3d_backprop_input_v2_polyphase_tiling_common.h"

namespace Ops {
namespace NN {
namespace Conv {
namespace Polyphase {

uint64_t DirectDenseTasks(const Conv3dBpInputV2RunInfo& run, uint64_t mDim, uint64_t nDim, uint64_t enlarge)
{
    if (run.batch_n <= 0 || run.groups <= 0 || enlarge == 0U) {
        return 0U;
    }
    uint64_t tasks = 1U;
    for (uint64_t factor :
         {static_cast<uint64_t>(run.batch_n), Ops::Base::CeilDiv<uint64_t>(run.groups, enlarge), mDim, nDim}) {
        if (factor == 0U || tasks > UINT32_MAX / factor) {
            return 0U;
        }
        tasks *= factor;
    }
    return tasks;
}

bool DirectDenseTensorFits(uint64_t first, uint64_t second, uint64_t third, uint64_t bytes)
{
    for (uint64_t extent : {first, second, third}) {
        if (extent == 0U || bytes > static_cast<uint64_t>(INT64_MAX) / extent) {
            return false;
        }
        bytes *= extent;
    }
    return true;
}

struct DirectDenseSearch {
    const Conv3dBpInputV2RunInfo& run;
    const Resources& resources;
    long double best = std::numeric_limits<long double>::max();
    Plan plan{};
};

struct DirectDenseTile {
    uint64_t channels;
    uint64_t tile;
    uint64_t m;
    uint64_t n;
    uint64_t mDim;
    uint64_t nDim;
    uint64_t tasks;
    uint64_t pBytes;
};

bool IsDirectDenseInput(const Conv3dBpInputV2RunInfo& run)
{
    if (run.batch_n <= 0 || run.groups <= 0 || run.dedy_cout <= 0 || run.dedx_cin <= 0 || run.dedy_w <= 0 ||
        run.dedx_w <= 0 || run.kernel_w <= 0 || run.stride_w <= 0 || run.dilation_w <= 0 ||
        run.dedy_cout % run.groups != 0 || run.dedx_cin % run.groups != 0) {
        return false;
    }
    const bool extended = run.batch_n > 1 || run.groups > 1;
    if (extended && (run.dedy_cout > MAX_CHANNELS || run.dedx_cin > MAX_CHANNELS || run.groups > MAX_CHANNELS ||
                     run.stride_w > DIRECT_MAX_STRIDE || run.dilation_w != 1 ||
                     static_cast<int64_t>(run.dedx_w) != (static_cast<int64_t>(run.dedy_w) - 1) * run.stride_w +
                                                             run.kernel_w - run.pad_l - run.pad_r)) {
        return false;
    }
    return true;
}

void RankDirectDenseTile(DirectDenseSearch& search, const DirectDenseTile& tileInfo, uint64_t k0, uint64_t chunk,
                         bool requestA, bool requestB)
{
    const auto& run = search.run;
    const auto& resources = search.resources;
    const uint64_t fullK = Ops::Base::CeilAlign<uint64_t>(run.dedy_cout / run.groups, CUBE_BLOCK);
    const uint64_t ci = run.dedy_cout / run.groups;
    const uint64_t kw = run.kernel_w;
    const uint64_t stride = run.stride_w;
    const uint64_t cores = std::min<uint64_t>(MAX_CORES, resources.cores);
    const uint64_t ka = requestA ? fullK : chunk;
    const uint64_t kb = requestB ? fullK : chunk;
    const bool aFull = requestA || ka == fullK;
    const bool bFull = requestB || kb == fullK;
    const uint64_t l1 = tileInfo.m * ka * BF16_BYTES * (aFull ? 1U : DOUBLE_BUFFER) +
                        tileInfo.n * kb * BF16_BYTES * (bFull ? 1U : DOUBLE_BUFFER);
    if (l1 > resources.l1) {
        return;
    }
    const uint64_t blocks = std::min(cores, tileInfo.tasks);
    const uint64_t waves = Ops::Base::CeilDiv(tileInfo.tasks, blocks);
    const long double cube = static_cast<long double>(tileInfo.m) * tileInfo.n * fullK * MAC_OPERATIONS;
    const long double gm = static_cast<long double>(tileInfo.m + tileInfo.channels * kw) * ci * BF16_BYTES;
    const long double epilogue = static_cast<long double>(tileInfo.channels) * tileInfo.tile * kw / stride;
    const uint64_t transfers = Ops::Base::CeilDiv(fullK, ka) + Ops::Base::CeilDiv(fullK, kb);
    const long double cost = waves *
                             (cube / MODEL_CUBE_THROUGHPUT + gm / MODEL_TRANSFER_THROUGHPUT +
                              tileInfo.pBytes / MODEL_TRANSFER_THROUGHPUT + epilogue / MODEL_EPILOGUE_THROUGHPUT +
                              transfers * MODEL_TRANSFER_SETUP + fullK / k0 * MODEL_K_TILE_SETUP);
    if (cost < search.best) {
        search.best = cost;
        search.plan.baseM = tileInfo.m;
        search.plan.baseN = tileInfo.n;
        search.plan.baseK = k0;
        search.plan.singleCoreM = tileInfo.tile;
        search.plan.channels = tileInfo.channels;
        search.plan.ka = ka;
        search.plan.kb = kb;
        search.plan.mDim = tileInfo.mDim;
        search.plan.nDim = tileInfo.nDim;
        search.plan.coreNum = blocks;
        search.plan.residency = static_cast<uint8_t>((aFull ? A_FULL : 0U) | (bFull ? B_FULL : 0U));
    }
}

void SearchDirectDenseK(DirectDenseSearch& search, const DirectDenseTile& tile)
{
    const auto& resources = search.resources;
    const uint64_t fullK = Ops::Base::CeilAlign<uint64_t>(search.run.dedy_cout / search.run.groups, CUBE_BLOCK);
    const uint64_t k0Max = std::min(fullK, std::min(resources.l0a / (BUFFERED_BF16_BYTES * tile.m),
                                                    resources.l0b / (BUFFERED_BF16_BYTES * tile.n)));
    for (uint64_t k0 = CUBE_BLOCK; k0 <= k0Max; k0 += CUBE_BLOCK) {
        if (fullK % k0 != 0U) {
            continue;
        }
        for (uint32_t residency = 0U; residency < RESIDENCY_CHOICES; ++residency) {
            const bool requestA = (residency & A_FULL) != 0U;
            const bool requestB = (residency & B_FULL) != 0U;
            for (uint64_t chunk = k0; chunk <= fullK; chunk += k0) {
                if (requestA && requestB && chunk != k0) {
                    break;
                }
                RankDirectDenseTile(search, tile, k0, chunk, requestA, requestB);
            }
        }
    }
}

void SearchDirectDenseTile(DirectDenseSearch& search, uint64_t channels, uint64_t tile, uint64_t n)
{
    const auto& run = search.run;
    const auto& resources = search.resources;
    const uint64_t co = run.dedx_cin / run.groups;
    const uint64_t wi = run.dedy_w;
    const uint64_t wo = run.dedx_w;
    const uint64_t stride = run.stride_w;
    const uint64_t receptive = (static_cast<uint64_t>(run.kernel_w) - 1U) * run.dilation_w;
    const uint64_t localDilation = run.dilation_w / std::gcd(stride, static_cast<uint64_t>(run.dilation_w));
    const uint64_t ubLimit = std::min<uint64_t>(DIRECT_UB_BYTES, resources.ub);
    const uint64_t upper = Ops::Base::CeilDiv(receptive + tile - 1U, stride) + VECTOR_FP32;
    const uint64_t lower = Ops::Base::CeilDiv(receptive, stride) + localDilation;
    if (upper > INT32_MAX || lower > INT32_MAX) {
        return;
    }
    const uint64_t m = Ops::Base::CeilAlign<uint64_t>(std::min(wi, (tile - 1U + receptive) / stride + 1U), CUBE_BLOCK);
    const uint64_t mDim = Ops::Base::CeilDiv(wo, tile);
    const uint64_t nDim = Ops::Base::CeilDiv(co, channels);
    const uint64_t tasks = DirectDenseTasks(run, mDim, nDim);
    const uint64_t outputBytes = Ops::Base::CeilAlign<uint64_t>(
        channels * Ops::Base::CeilAlign<uint64_t>(tile, CUBE_BLOCK) * sizeof(uint16_t), DATA_BLOCK_BYTES);
    const uint64_t biasBytes = Ops::Base::CeilAlign<uint64_t>(channels * sizeof(float), DATA_BLOCK_BYTES);
    const uint64_t pBytes = Ops::Base::CeilAlign<uint64_t>(m * n * sizeof(float), DATA_BLOCK_BYTES);
    const uint64_t ub = DOUBLE_BUFFER * pBytes + DOUBLE_BUFFER * outputBytes + biasBytes;
    const uint64_t l0c = m * n * sizeof(float);
    if (m == 0U || m > DIRECT_MAX_M || tasks == 0U || tasks > UINT32_MAX || ub > ubLimit || l0c > resources.l0c) {
        return;
    }
    SearchDirectDenseK(search, {channels, tile, m, n, mDim, nDim, tasks, pBytes});
}

bool BuildDirectDense(const Conv3dBpInputV2RunInfo& run, const Resources& resources, Plan& plan)
{
    plan = {};
    if (!IsDirectDenseInput(run)) {
        return false;
    }
    const uint64_t ci = run.dedy_cout / run.groups;
    const uint64_t co = run.dedx_cin / run.groups;
    const uint64_t wi = run.dedy_w;
    const uint64_t wo = run.dedx_w;
    const uint64_t kw = run.kernel_w;
    const uint64_t fullK = Ops::Base::CeilAlign<uint64_t>(ci, CUBE_BLOCK);
    const uint64_t cores = std::min<uint64_t>(MAX_CORES, resources.cores);
    const uint64_t ubLimit = std::min<uint64_t>(DIRECT_UB_BYTES, resources.ub);
    if (cores == 0U || co * kw > UINT32_MAX || ci > UINT32_MAX - (CUBE_BLOCK - 1U) ||
        !DirectDenseTensorFits(run.batch_n, run.dedy_cout, wi, sizeof(uint16_t)) ||
        !DirectDenseTensorFits(run.batch_n, run.dedx_cin, wo, sizeof(uint16_t)) ||
        !DirectDenseTensorFits(run.dedy_cout, co, kw, sizeof(uint16_t)) ||
        !DirectDenseTensorFits(1U, 1U, run.dedx_cin, sizeof(float))) {
        return false;
    }
    const uint64_t channelLimit = std::min<uint64_t>(co, DIRECT_MAX_N / kw);
    DirectDenseSearch search{run, resources};
    for (uint64_t channels = 1U; channels <= channelLimit; ++channels) {
        const uint64_t n = Ops::Base::CeilAlign<uint64_t>(channels * kw, CUBE_BLOCK);
        const uint64_t maxTile = std::min<uint64_t>(DIRECT_MAX_WIDTH,
                                                    std::min<uint64_t>(wo, ubLimit / (FP32_BYTES * channels)));
        for (uint64_t ordinal = 0U; ordinal <= maxTile / CUBE_BLOCK; ++ordinal) {
            const uint64_t tile = ordinal == 0U ? maxTile : ordinal * CUBE_BLOCK;
            if (tile == 0U) {
                continue;
            }
            SearchDirectDenseTile(search, channels, tile, n);
        }
    }
    plan = search.plan;
    return plan.coreNum != 0U && SetSegments(fullK, plan.baseK, plan);
}

// E=1 keeps the original search above. Only multi-wave grouped work is refined.
bool DirectDenseGroupsFit(const Conv3dBpInputV2RunInfo& run, const Resources& resources, const Plan& plan)
{
    const uint64_t ci = run.dedy_cout / run.groups;
    const uint64_t co = run.dedx_cin / run.groups;
    const uint64_t e = plan.enlarge;
    const uint64_t c = e * co;
    const uint64_t k = Ops::Base::CeilAlign<uint64_t>(e * ci, CUBE_BLOCK);
    const uint64_t n = Ops::Base::CeilAlign<uint64_t>(c * run.kernel_w, CUBE_BLOCK);
    const uint64_t m = plan.baseM;
    const uint64_t w = plan.singleCoreM;
    if (e <= 1U || e > std::min<uint64_t>(CUBE_BLOCK, run.groups) || c * run.kernel_w > DIRECT_MAX_N ||
        plan.channels != c || plan.fullK != k || plan.baseN != n || plan.nDim != 1U || plan.ka != k || plan.kb != k ||
        plan.residency != AB_FULL || plan.baseK == 0U || k % plan.baseK != 0U || m == 0U || m > DIRECT_MAX_M ||
        w == 0U || w > DIRECT_MAX_WIDTH || k * n > UINT16_MAX ||
        n * (CUBE_BLOCK - 1U) + (GATHER_COLUMNS - 1U) > UINT16_MAX ||
        ci * n + co * run.kernel_w >= (1U << NDDMA_UB_STRIDE_BITS) ||
        ci * co * run.kernel_w >= (1ULL << NDDMA_GM_STRIDE_BITS)) {
        return false;
    }
    const uint64_t pBytes = Ops::Base::CeilAlign<uint64_t>(FP32_BYTES * m * n, DATA_BLOCK_BYTES);
    const uint64_t yBytes = Ops::Base::CeilAlign<uint64_t>(
        BF16_BYTES * c * Ops::Base::CeilAlign<uint64_t>(w, CUBE_BLOCK), DATA_BLOCK_BYTES);
    const uint64_t packBytes = Ops::Base::CeilAlign<uint64_t>(BF16_BYTES * k * n, DATA_BLOCK_BYTES);
    const uint64_t ub = DOUBLE_BUFFER * pBytes + DOUBLE_BUFFER * yBytes +
                        Ops::Base::CeilAlign<uint64_t>(FP32_BYTES * c, DATA_BLOCK_BYTES) +
                        FILTER_PACK_BUFFERS * packBytes + VECTOR_BYTES;
    return ub <= std::min<uint64_t>(DIRECT_UB_BYTES, resources.ub) && BF16_BYTES * (m + n) * k <= resources.l1 &&
           BUFFERED_BF16_BYTES * m * plan.baseK <= resources.l0a &&
           BUFFERED_BF16_BYTES * n * plan.baseK <= resources.l0b && FP32_BYTES * m * n <= resources.l0c;
}

long double DirectDenseGroupScore(const Conv3dBpInputV2RunInfo& run, bool bias, const Resources& resources,
                                  const Plan& plan)
{
    const uint64_t tasks = DirectDenseTasks(run, plan.mDim, plan.nDim, plan.enlarge);
    const uint64_t blocks = std::min<uint64_t>(tasks, std::min<uint64_t>(MAX_CORES, resources.cores));
    const uint64_t waves = Ops::Base::CeilDiv(tasks, blocks);
    const bool dual = tasks <= blocks;
    const uint64_t ci = run.dedy_cout / run.groups;
    const uint64_t co = run.dedx_cin / run.groups;
    const uint64_t c = plan.channels;
    const uint64_t w = plan.singleCoreM;
    const uint64_t k = plan.fullK;
    const uint64_t stride = run.stride_w;
    const uint64_t kw = run.kernel_w;
    const uint64_t laneC = dual ? Ops::Base::CeilDiv(c, static_cast<uint64_t>(AIV_PER_AIC)) : c;
    const uint64_t phase = std::min(w, stride);
    const uint64_t vectors = w / (VECTOR_FP32 * stride) * stride + std::min(w % (VECTOR_FP32 * stride), stride);
    const uint64_t taps = Ops::Base::CeilDiv(w, VECTOR_FP32 * stride) * kw;
    const long double matrix = static_cast<long double>(plan.baseM) * plan.baseN;
    const long double gm = MODEL_BF16_BYTES * plan.baseM * plan.enlarge * ci +
                           (plan.enlarge == 1U ? MODEL_BF16_BYTES * ci * c * kw :
                                                 MODEL_BF16_BYTES * plan.enlarge * ci * co * kw);
    const long double pack = plan.enlarge > 1U ?
                                 MODEL_PACK_OPERATIONS * k * plan.baseN / MODEL_TRANSFER_THROUGHPUT + MODEL_PACK_SETUP :
                                 0.0L;
    return waves * (MODEL_MAC_OPERATIONS * matrix * k / MODEL_CUBE_THROUGHPUT + gm / MODEL_TRANSFER_THROUGHPUT +
                    MODEL_FP32_BYTES * matrix * (dual ? AIV_PER_AIC : 1U) / MODEL_TRANSFER_THROUGHPUT +
                    MODEL_BF16_BYTES * c * w / MODEL_TRANSFER_THROUGHPUT +
                    (MODEL_VECTOR_SETUP + MODEL_BIAS_SETUP * bias) * laneC * vectors + MODEL_TAP_SETUP * laneC * taps +
                    MODEL_PHASE_SETUP * phase + MODEL_TASK_SETUP +
                    MODEL_GROUP_TRANSFER_SETUP *
                        (Ops::Base::CeilDiv<uint64_t>(k, plan.ka) + Ops::Base::CeilDiv<uint64_t>(k, plan.kb)) +
                    MODEL_K_TILE_SETUP * k / plan.baseK + pack);
}

Plan MakeDirectDenseGroupPlan(uint64_t e, uint64_t c, uint64_t k, uint64_t n, uint64_t m, uint64_t tile, uint64_t mDim,
                              uint64_t cores, uint64_t tasks, uint64_t k0)
{
    Plan candidate{};
    candidate.baseM = m;
    candidate.baseN = n;
    candidate.baseK = k0;
    candidate.singleCoreM = tile;
    candidate.channels = c;
    candidate.ka = k;
    candidate.kb = k;
    candidate.mDim = mDim;
    candidate.nDim = 1U;
    candidate.coreNum = std::min(cores, tasks);
    candidate.residency = AB_FULL;
    candidate.enlarge = e;
    SetSegments(k, k0, candidate);
    return candidate;
}

void RefineDirectDenseGroupTile(const Conv3dBpInputV2RunInfo& run, bool bias, const Resources& resources, uint64_t e,
                                uint64_t tile, long double& best, Plan& plan)
{
    const uint64_t ci = run.dedy_cout / run.groups;
    const uint64_t co = run.dedx_cin / run.groups;
    const uint64_t c = e * co;
    const uint64_t k = Ops::Base::CeilAlign<uint64_t>(e * ci, CUBE_BLOCK);
    const uint64_t n = Ops::Base::CeilAlign<uint64_t>(c * run.kernel_w, CUBE_BLOCK);
    const uint64_t receptive = static_cast<uint64_t>(run.kernel_w - 1) * run.dilation_w;
    const uint64_t cores = std::min<uint64_t>(MAX_CORES, resources.cores);
    const uint64_t m = Ops::Base::CeilAlign<uint64_t>(
        std::min<uint64_t>(run.dedy_w, (tile - 1U + receptive) / run.stride_w + 1U), CUBE_BLOCK);
    const uint64_t mDim = Ops::Base::CeilDiv<uint64_t>(run.dedx_w, tile);
    const uint64_t tasks = DirectDenseTasks(run, mDim, 1U, e);
    if (tasks == 0U) {
        return;
    }
    const uint64_t k0Max = std::min(
        k, std::min(resources.l0a / (BUFFERED_BF16_BYTES * m), resources.l0b / (BUFFERED_BF16_BYTES * n)));
    for (uint64_t k0 = CUBE_BLOCK; k0 <= k0Max; k0 += CUBE_BLOCK) {
        if (k % k0 != 0U) {
            continue;
        }
        Plan candidate = MakeDirectDenseGroupPlan(e, c, k, n, m, tile, mDim, cores, tasks, k0);
        if (!DirectDenseGroupsFit(run, resources, candidate)) {
            continue;
        }
        const long double score = DirectDenseGroupScore(run, bias, resources, candidate);
        if (score < best) {
            best = score;
            plan = candidate;
        }
    }
}

void RefineDirectDenseGroups(const Conv3dBpInputV2RunInfo& run, bool bias, const Resources& resources, Plan& plan)
{
    const uint64_t cores = std::min<uint64_t>(MAX_CORES, resources.cores);
    if (run.groups <= 1 || DirectDenseTasks(run, plan.mDim, plan.nDim) <= cores) {
        return;
    }
    const uint64_t ci = run.dedy_cout / run.groups;
    const uint64_t co = run.dedx_cin / run.groups;
    const uint64_t eMax = std::min<uint64_t>(run.groups, std::lcm(CUBE_BLOCK / std::gcd<uint64_t>(ci, CUBE_BLOCK),
                                                                  CUBE_BLOCK / std::gcd<uint64_t>(co, CUBE_BLOCK)));
    const uint64_t baseK = Ops::Base::CeilAlign<uint64_t>(ci, CUBE_BLOCK);
    const uint64_t baseN = Ops::Base::CeilAlign<uint64_t>(co * run.kernel_w, CUBE_BLOCK);
    const uint64_t ubLimit = std::min<uint64_t>(DIRECT_UB_BYTES, resources.ub);
    long double best = GROUP_REFINE_MAX_COST_RATIO * DirectDenseGroupScore(run, bias, resources, plan);
    for (uint64_t e = MIN_GROUP_ENLARGE; e <= eMax; ++e) {
        const uint64_t c = e * co;
        const uint64_t k = Ops::Base::CeilAlign<uint64_t>(e * ci, CUBE_BLOCK);
        const uint64_t n = Ops::Base::CeilAlign<uint64_t>(c * run.kernel_w, CUBE_BLOCK);
        if (c * run.kernel_w > DIRECT_MAX_N ||
            REFINE_RATIO_DENOMINATOR * k * n > REFINE_MAX_OVERHEAD_NUMERATOR * e * baseK * baseN) {
            continue;
        }
        const uint64_t maxTile = std::min<uint64_t>(DIRECT_MAX_WIDTH,
                                                    std::min<uint64_t>(run.dedx_w, ubLimit / (FP32_BYTES * c)));
        for (uint64_t ordinal = 0U; ordinal <= maxTile / CUBE_BLOCK; ++ordinal) {
            const uint64_t tile = ordinal == 0U ? maxTile : ordinal * CUBE_BLOCK;
            if (tile == 0U) {
                continue;
            }
            RefineDirectDenseGroupTile(run, bias, resources, e, tile, best, plan);
        }
    }
}

bool AdmitDirectDenseMultiWave(const Conv3dBpInputV2RunInfo& run)
{
    constexpr uint64_t computeResidentChannels = COMPUTE_RESIDENT_CHANNEL_BLOCKS * CUBE_BLOCK;
    return static_cast<uint64_t>(run.dedy_cout) >= computeResidentChannels || (run.kernel_w == 1 && run.dedx_cin == 1);
}

} // namespace Polyphase
} // namespace Conv
} // namespace NN
} // namespace Ops
