/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "conv3d_backprop_input_v2_polyphase_tiling.h"

#include <algorithm>
#include <array>
#include <limits>
#include <numeric>

#include <util/math_util.h>

#include "conv/common/op_host/op_tiling/conv_platform_util.h"
#include "conv/conv3d_backprop_input_v2/op_kernel/conv3d_backprop_input_v2_arch35_tiling_key.h"
#include "op_host/tiling_templates_registry.h"

namespace {

using Ops::NN::Conv::Conv3dBpInputV2RunInfo;
using Ops::NN::Conv::PlatformInfo;

constexpr uint32_t kBlock = 16U;
constexpr uint32_t kAivPerAic = 2U;
constexpr uint32_t kMaxCores = 36U;
constexpr uint32_t kDataBlockBytes = 32U;
constexpr uint32_t kVectorBytes = 256U;
constexpr uint32_t kMaxLoadWidth = 65535U;
constexpr uint32_t kMaxMmadK = 4095U;
constexpr uint8_t kAllPhases = 1U;
constexpr uint8_t kOnePhase = 2U;
constexpr uint8_t kVersion = 2U;
constexpr uint8_t kBiasFlag = 1U;
constexpr uint8_t kDenseFlag = 2U;
constexpr uint8_t kCoarseFlag = 4U;
constexpr uint8_t kPersistL0Flag = 8U;
constexpr uint8_t kDualAivFlag = 16U;
constexpr uint8_t kSegmentedDepthwiseFlag = 32U;
constexpr uint8_t kSegmentedParallelFlag = 64U;
constexpr uint32_t kSegmentCapacity = 64U;
constexpr uint8_t kSegmentedDenseFlag = 128U;
constexpr uint64_t kSegmentedUbBytes = 221184U;
constexpr size_t kTransposeOutputPaddingIndex = 5U;
enum class Mode : uint8_t {
    PHASED = 0U,
    DIRECT_DENSE = 2U,
};

struct Resources {
    uint64_t cores = 0U;
    uint64_t l1 = 0U;
    uint64_t l0a = 0U;
    uint64_t l0b = 0U;
    uint64_t l0c = 0U;
    uint64_t ub = 0U;
};

struct Plan {
    Mode mode = Mode::PHASED;
    uint32_t baseM = 0U;
    uint32_t baseN = kBlock;
    uint32_t baseK = 0U;
    uint32_t singleCoreM = 0U;
    uint32_t mDim = 0U;
    uint32_t nDim = 0U;
    uint32_t coreNum = 0U;
    uint32_t fullK = 0U;
    uint32_t kSegments = 0U;
    uint32_t kTail = 0U;
    uint32_t channels = 0U;
    uint32_t ka = 0U;
    uint32_t kb = 0U;
    uint32_t enlarge = 1U;
    uint8_t residency = 0U;
    bool coarse = false;
    bool persistL0 = false;
    bool segmentedDepthwise = false;
    uint32_t phaseGroups = 1U;
    uint32_t phaseWidth = 0U;
    bool segmentedDense = false;
};

bool SetSegments(uint64_t fullK, uint64_t baseK, Plan& plan)
{
    if (fullK == 0U || baseK == 0U || fullK > UINT32_MAX || baseK > UINT32_MAX) {
        return false;
    }
    const uint64_t segments = Ops::Base::CeilDiv(fullK, baseK);
    const uint64_t tail = fullK - (segments - 1U) * baseK;
    if (segments > UINT32_MAX || tail == 0U || tail > baseK) {
        return false;
    }
    plan.fullK = static_cast<uint32_t>(fullK);
    plan.kSegments = static_cast<uint32_t>(segments);
    plan.kTail = static_cast<uint32_t>(tail);
    return true;
}

bool IsDepthwise(const Conv3dBpInputV2RunInfo& run)
{
    return run.groups == run.dedy_cout && run.groups == run.dedx_cin;
}

bool IsStrictDepthwise(const Conv3dBpInputV2RunInfo& run, bool bias)
{
    return !bias && IsDepthwise(run) && run.stride_w == 2 && run.kernel_w == 12 && run.dilation_w == 1 &&
           run.pad_l == 0 && run.pad_r == 0;
}

bool IsStrictDense(const Conv3dBpInputV2RunInfo& run)
{
    return run.groups == 1 && run.dedy_cout % static_cast<int32_t>(kBlock) == 0 && run.dedy_cout == 2 * run.dedx_cin &&
           run.stride_w >= 2 && run.stride_w <= 5 && run.kernel_w == 2 * run.stride_w && run.dilation_w == 1 &&
           run.pad_l == 0 && run.pad_r == 0;
}

bool IsPolyphaseInput(const gert::TilingContext* context, optiling::OpTypeV2 opType, const Conv3dBpInputV2RunInfo& run)
{
    if (run.dedy_d != 1 || run.dedy_h != 1 || run.dedx_d != 1 || run.dedx_h != 1 || run.kernel_d != 1 ||
        run.kernel_h != 1 || run.stride_d != 1 || run.stride_h != 1 || run.dilation_d != 1 || run.dilation_h != 1 ||
        run.pad_h != 0 || run.pad_t != 0 || run.pad_u != 0 || run.pad_d != 0 || run.pad_l < 0 || run.pad_r < 0 ||
        run.outBackpropFormat != ge::FORMAT_NCDHW || run.filterFormat != ge::FORMAT_NCDHW ||
        run.yFormat != ge::FORMAT_NCDHW || run.hf32_flag != 0 || run.enRelu0 != 0U || run.enRelu1 != 0U ||
        run.quantMode0 != 0U || run.quantMode1 != 0U || run.offsetX != 0 || run.fixedShiftVal != 0U) {
        return false;
    }
    const bool isDx = opType == optiling::OpTypeV2::kConv3DBackpropInputV2;
    const auto* yDesc = context->GetOutputDesc(0U);
    return (isDx || opType == optiling::OpTypeV2::kConv3DTransposeV2) && yDesc != nullptr &&
           yDesc->GetDataType() == ge::DT_BF16;
}

Resources GetResources(const PlatformInfo& platform, uint64_t cores)
{
    return {cores, platform.l1_size, platform.l0_ab_size, platform.l0_ab_size, platform.l0_c_size, platform.ub_size};
}

bool AivFits(uint64_t stride, uint64_t outputM, bool dense, const Resources& resources)
{
    const uint64_t phase = stride * kBlock * outputM;
    const uint64_t row = stride * outputM;
    const uint64_t stored = Ops::Base::CeilAlign<uint64_t>(
        row, stride == 2U ? static_cast<uint64_t>(kBlock) : kVectorBytes / 2U);
    if (row > UINT16_MAX || phase > UINT16_MAX) {
        return false;
    }
    uint64_t bytes = phase * (dense ? sizeof(float) : sizeof(uint16_t));
    if (dense) {
        bytes += phase * sizeof(uint16_t);
    }
    bytes += kBlock * stored * sizeof(uint16_t);
    bytes += dense ? kBlock * sizeof(float) : 0U;
    bytes += stride == 2U ? 0U : Ops::Base::CeilAlign<uint64_t>(stored * sizeof(uint16_t), 32U);
    return Ops::Base::CeilAlign<uint64_t>(bytes, 32U) <= resources.ub / 2U;
}

bool OriginalFits(const Conv3dBpInputV2RunInfo& run, const Resources& resources, bool dense, uint8_t residency,
                  uint64_t baseM, uint64_t baseK, uint64_t stripe)
{
    const uint64_t q = run.kernel_w / run.stride_w;
    const uint64_t alignedCout = dense ? run.dedy_cout : kBlock;
    const uint64_t l0K = dense ? baseK / q : baseK;
    if (q == 0U || baseM == 0U || baseK == 0U || l0K == 0U || stripe == 0U) {
        return false;
    }
    const uint64_t a1 = Ops::Base::CeilAlign<uint64_t>(alignedCout * (stripe + q - 1U) * sizeof(uint16_t),
                                                       static_cast<uint64_t>(kDataBlockBytes));
    const uint64_t phaseB1 = kBlock * alignedCout * q * sizeof(uint16_t);
    const uint64_t resident = residency == kAllPhases ? run.stride_w : 1U;
    const uint64_t l1 = a1 + 2U * phaseB1 * resident;
    if (l1 > resources.l1) {
        return false;
    }
    const uint64_t l0a = Ops::Base::CeilAlign<uint64_t>(baseM * l0K * sizeof(uint16_t), 512U);
    const uint64_t l0b = Ops::Base::CeilAlign<uint64_t>(kBlock * l0K * sizeof(uint16_t), 512U);
    const uint64_t l0c = Ops::Base::CeilAlign<uint64_t>(baseM * kBlock * sizeof(float), 1024U);
    const uint64_t aiv1 = dense ? phaseB1 : 2U * phaseB1 + kVectorBytes;
    const uint64_t outputM = residency == kAllPhases ? baseM : stripe;
    return 2U * l0a <= resources.l0a && 2U * l0b <= resources.l0b && l0c <= resources.l0c && aiv1 <= resources.ub &&
           AivFits(run.stride_w, outputM, dense, resources);
}

bool BuildOriginal(const Conv3dBpInputV2RunInfo& run, const Resources& resources, bool dense, Plan& plan)
{
    const uint64_t q = run.kernel_w / run.stride_w;
    const uint64_t alignedCout = dense ? run.dedy_cout : kBlock;
    const uint64_t fullK = alignedCout * q;
    const uint64_t kStep = q * kBlock;
    const uint64_t outputTiles = dense ? run.dedx_cin : run.groups;
    const uint64_t nDim = Ops::Base::CeilDiv(outputTiles, static_cast<uint64_t>(kBlock));
    const uint64_t width = run.dedy_w + q - 1U;
    const uint64_t available = resources.cores;
    if (q == 0U || fullK > kMaxMmadK || fullK > UINT16_MAX || nDim == 0U || available == 0U) {
        return false;
    }
    constexpr std::array<uint32_t, 16> baseMValues{256U, 240U, 224U, 208U, 192U, 176U, 160U, 144U,
                                                   128U, 112U, 96U,  80U,  64U,  48U,  32U,  16U};
    bool found = false;
    std::array<uint64_t, 12> best{};
    for (uint8_t residency : {kAllPhases, kOnePhase}) {
        for (uint64_t baseM : baseMValues) {
            const uint64_t shapeEnd = Ops::Base::CeilAlign<uint64_t>(width, baseM);
            if (q - 1U > kMaxLoadWidth) {
                continue;
            }
            const uint64_t fieldEnd = (kMaxLoadWidth - (q - 1U)) / baseM * baseM;
            if (std::min(shapeEnd, fieldEnd) / baseM > kMaxLoadWidth / kBlock) {
                return false;
            }
            for (uint64_t baseK = kStep; baseK <= fullK; baseK += kStep) {
                for (uint64_t stripe = baseM; stripe <= std::min(shapeEnd, fieldEnd); stripe += baseM) {
                    if (!OriginalFits(run, resources, dense, residency, baseM, baseK, stripe)) {
                        break;
                    }
                    const uint64_t mDim = Ops::Base::CeilDiv(width, stripe);
                    const uint64_t workPerBatch = nDim * mDim;
                    if (workPerBatch == 0U || workPerBatch > UINT32_MAX ||
                        static_cast<uint64_t>(run.batch_n) > UINT32_MAX / workPerBatch) {
                        continue;
                    }
                    const uint64_t work = static_cast<uint64_t>(run.batch_n) * workPerBatch;
                    const uint64_t cores = std::min(work, available);
                    const uint64_t waves = Ops::Base::CeilDiv(work, available);
                    const uint64_t slots = waves * available;
                    const uint64_t filterBytes = work * run.stride_w * kBlock * q * sizeof(uint16_t);
                    const uint64_t inputBytes = work * alignedCout * (stripe + q - 1U) * sizeof(uint16_t);
                    const uint64_t overlapBytes = work * alignedCout * (q - 1U) * sizeof(uint16_t);
                    const uint64_t innerTiles = work * Ops::Base::CeilDiv(stripe, baseM);
                    const uint64_t innerOps = innerTiles * run.stride_w * Ops::Base::CeilDiv(fullK, baseK);
                    const std::array<uint64_t, 12> score{waves,
                                                         slots - work,
                                                         innerOps,
                                                         innerTiles * run.stride_w,
                                                         filterBytes,
                                                         inputBytes,
                                                         overlapBytes,
                                                         nDim * kBlock - outputTiles,
                                                         mDim * stripe - width,
                                                         static_cast<uint64_t>(residency == kOnePhase),
                                                         UINT64_MAX - baseK,
                                                         UINT64_MAX - baseM};
                    if (!found || score < best) {
                        found = true;
                        best = score;
                        plan = {};
                        plan.baseM = baseM;
                        plan.baseK = baseK;
                        plan.singleCoreM = stripe;
                        plan.mDim = mDim;
                        plan.nDim = nDim;
                        plan.coreNum = cores;
                        plan.residency = residency;
                    }
                }
            }
        }
    }
    return found && SetSegments(fullK, plan.baseK, plan);
}

uint64_t CoarseUbBytes(uint64_t stride, uint64_t baseM)
{
    // Match PrepareCoarseLayout: coarse uses one AIV0 bank with 32 output channels.
    // FP32 phases, BF16 phases, output, bias and gather indices are simultaneously live.
    constexpr uint64_t channels = 32U;
    const uint64_t phaseElements = stride * channels * baseM;
    const uint64_t outputElements = Ops::Base::CeilAlign<uint64_t>(stride * baseM, kVectorBytes / 2U);
    uint64_t bytes = Ops::Base::CeilAlign<uint64_t>(phaseElements * sizeof(float), kDataBlockBytes);
    bytes += Ops::Base::CeilAlign<uint64_t>(phaseElements * sizeof(uint16_t), kDataBlockBytes);
    bytes += Ops::Base::CeilAlign<uint64_t>(channels * outputElements * sizeof(uint16_t), kDataBlockBytes);
    bytes += channels * sizeof(float);
    bytes += Ops::Base::CeilAlign<uint64_t>(outputElements * sizeof(uint16_t), kDataBlockBytes);
    return Ops::Base::CeilAlign<uint64_t>(bytes, kDataBlockBytes);
}

bool BuildCoarse(const Conv3dBpInputV2RunInfo& run, const Resources& resources, Plan& plan)
{
    if (run.dedy_w > 1520 || !IsStrictDense(run)) {
        return false;
    }
    const uint64_t q = run.kernel_w / run.stride_w;
    uint64_t baseM = 256U;
    while (baseM != 0U && CoarseUbBytes(run.stride_w, baseM) > resources.ub) {
        baseM -= kBlock;
    }
    if (baseM == 0U) {
        return false;
    }
    const uint64_t baseK = std::min<uint64_t>(256U, run.dedy_cout * q);
    const uint64_t channelTile = baseK / q;
    const uint64_t nDim = Ops::Base::CeilDiv<uint64_t>(run.dedx_cin, 32U);
    const uint64_t mDim = Ops::Base::CeilDiv<uint64_t>(run.dedy_w + q - 1U, baseM);
    const uint64_t workPerBatch = nDim * mDim;
    if (workPerBatch == 0U || workPerBatch > UINT32_MAX ||
        static_cast<uint64_t>(run.batch_n) > UINT32_MAX / workPerBatch) {
        return false;
    }
    const uint64_t work = static_cast<uint64_t>(run.batch_n) * workPerBatch;
    const uint64_t a1 = run.dedy_cout * (baseM + q - 1U) * sizeof(uint16_t);
    const uint64_t b1 = channelTile * run.kernel_w * 32U * sizeof(uint16_t);
    if (channelTile == 0U || channelTile % kBlock != 0U || a1 + 2U * b1 > resources.l1 ||
        baseM * channelTile * sizeof(uint16_t) > resources.l0a ||
        32U * channelTile * sizeof(uint16_t) > resources.l0b ||
        baseM * 32U * sizeof(float) * run.stride_w > resources.l0c) {
        return false;
    }
    plan = {};
    plan.baseM = baseM;
    plan.baseN = 32U;
    plan.baseK = baseK;
    plan.singleCoreM = baseM;
    plan.mDim = mDim;
    plan.nDim = nDim;
    plan.coreNum = std::min<uint64_t>(work, resources.cores);
    plan.residency = kOnePhase;
    plan.coarse = true;
    return plan.coreNum != 0U && SetSegments(run.dedy_cout * q, baseK, plan);
}

uint64_t DirectDenseTasks(const Conv3dBpInputV2RunInfo& run, uint64_t mDim, uint64_t nDim, uint64_t enlarge = 1U)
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

bool BuildDirectDense(const Conv3dBpInputV2RunInfo& run, const Resources& resources, Plan& plan)
{
    plan = {};
    if (run.batch_n <= 0 || run.groups <= 0 || run.dedy_cout <= 0 || run.dedx_cin <= 0 || run.dedy_w <= 0 ||
        run.dedx_w <= 0 || run.kernel_w <= 0 || run.stride_w <= 0 || run.dilation_w <= 0 ||
        run.dedy_cout % run.groups != 0 || run.dedx_cin % run.groups != 0) {
        return false;
    }
    const bool extended = run.batch_n > 1 || run.groups > 1;
    if (extended &&
        (run.dedy_cout > 768 || run.dedx_cin > 768 || run.groups > 768 || run.stride_w > 64 || run.dilation_w != 1 ||
         static_cast<int64_t>(run.dedx_w) !=
             (static_cast<int64_t>(run.dedy_w) - 1) * run.stride_w + run.kernel_w - run.pad_l - run.pad_r)) {
        return false;
    }
    const uint64_t ci = run.dedy_cout / run.groups;
    const uint64_t co = run.dedx_cin / run.groups;
    const uint64_t wi = run.dedy_w;
    const uint64_t wo = run.dedx_w;
    const uint64_t kw = run.kernel_w;
    const uint64_t stride = run.stride_w;
    const uint64_t receptive = (kw - 1U) * run.dilation_w;
    const uint64_t fullK = Ops::Base::CeilAlign<uint64_t>(ci, kBlock);
    const uint64_t cores = std::min<uint64_t>(kMaxCores, resources.cores);
    const uint64_t ubLimit = std::min<uint64_t>(253952U, resources.ub);
    if (cores == 0U || co * kw > UINT32_MAX || ci > UINT32_MAX - 15U ||
        !DirectDenseTensorFits(run.batch_n, run.dedy_cout, wi, sizeof(uint16_t)) ||
        !DirectDenseTensorFits(run.batch_n, run.dedx_cin, wo, sizeof(uint16_t)) ||
        !DirectDenseTensorFits(run.dedy_cout, co, kw, sizeof(uint16_t)) ||
        !DirectDenseTensorFits(1U, 1U, run.dedx_cin, sizeof(float))) {
        return false;
    }
    const uint64_t localDilation = run.dilation_w / std::gcd(stride, static_cast<uint64_t>(run.dilation_w));
    const uint64_t channelLimit = std::min<uint64_t>(co, 1024U / kw);
    long double best = std::numeric_limits<long double>::max();
    for (uint64_t channels = 1U; channels <= channelLimit; ++channels) {
        const uint64_t n = Ops::Base::CeilAlign<uint64_t>(channels * kw, kBlock);
        const uint64_t maxTile = std::min<uint64_t>(65520U, std::min<uint64_t>(wo, ubLimit / (4U * channels)));
        for (uint64_t ordinal = 0U; ordinal <= maxTile / 16U; ++ordinal) {
            const uint64_t tile = ordinal == 0U ? maxTile : ordinal * 16U;
            if (tile == 0U) {
                continue;
            }
            const uint64_t upper = Ops::Base::CeilDiv(receptive + tile - 1U, stride) + 64U;
            const uint64_t lower = Ops::Base::CeilDiv(receptive, stride) + localDilation;
            if (upper > INT32_MAX || lower > INT32_MAX) {
                continue;
            }
            const uint64_t m = Ops::Base::CeilAlign<uint64_t>(std::min(wi, (tile - 1U + receptive) / stride + 1U),
                                                              kBlock);
            const uint64_t mDim = Ops::Base::CeilDiv(wo, tile);
            const uint64_t nDim = Ops::Base::CeilDiv(co, channels);
            const uint64_t tasks = DirectDenseTasks(run, mDim, nDim);
            const uint64_t outputBytes = Ops::Base::CeilAlign<uint64_t>(
                channels * Ops::Base::CeilAlign<uint64_t>(tile, kBlock) * sizeof(uint16_t), 32U);
            const uint64_t biasBytes = Ops::Base::CeilAlign<uint64_t>(channels * sizeof(float), 32U);
            const uint64_t pBytes = Ops::Base::CeilAlign<uint64_t>(m * n * sizeof(float), 32U);
            const uint64_t ub = 2U * pBytes + 2U * outputBytes + biasBytes;
            const uint64_t l0c = m * n * sizeof(float);
            if (m == 0U || m > 16384U || tasks == 0U || tasks > UINT32_MAX || ub > ubLimit || l0c > resources.l0c) {
                continue;
            }
            const uint64_t k0Max = std::min(fullK, std::min(resources.l0a / (4U * m), resources.l0b / (4U * n)));
            for (uint64_t k0 = kBlock; k0 <= k0Max; k0 += kBlock) {
                if (fullK % k0 != 0U) {
                    continue;
                }
                for (uint32_t residency = 0U; residency < 4U; ++residency) {
                    const bool requestA = (residency & 1U) != 0U;
                    const bool requestB = (residency & 2U) != 0U;
                    for (uint64_t chunk = k0; chunk <= fullK; chunk += k0) {
                        if (requestA && requestB && chunk != k0) {
                            break;
                        }
                        const uint64_t ka = requestA ? fullK : chunk;
                        const uint64_t kb = requestB ? fullK : chunk;
                        const bool aFull = requestA || ka == fullK;
                        const bool bFull = requestB || kb == fullK;
                        const uint64_t l1 = m * ka * 2U * (aFull ? 1U : 2U) + n * kb * 2U * (bFull ? 1U : 2U);
                        if (l1 > resources.l1) {
                            continue;
                        }
                        const uint64_t blocks = std::min(cores, tasks);
                        const uint64_t waves = Ops::Base::CeilDiv(tasks, blocks);
                        const long double cube = static_cast<long double>(m) * n * fullK * 2U;
                        const long double gm = static_cast<long double>(m + channels * kw) * ci * 2U;
                        const long double epilogue = static_cast<long double>(channels) * tile * kw / stride;
                        const uint64_t transfers = Ops::Base::CeilDiv(fullK, ka) + Ops::Base::CeilDiv(fullK, kb);
                        const long double cost = waves * (cube / 8192.0L + gm / 128.0L + pBytes / 128.0L +
                                                          epilogue / 64.0L + transfers * 8.0L + fullK / k0 * 2.0L);
                        if (cost < best) {
                            best = cost;
                            plan.baseM = m;
                            plan.baseN = n;
                            plan.baseK = k0;
                            plan.singleCoreM = tile;
                            plan.channels = channels;
                            plan.ka = ka;
                            plan.kb = kb;
                            plan.mDim = mDim;
                            plan.nDim = nDim;
                            plan.coreNum = blocks;
                            plan.residency = static_cast<uint8_t>((aFull ? 1U : 0U) | (bFull ? 2U : 0U));
                        }
                    }
                }
            }
        }
    }
    return plan.coreNum != 0U && SetSegments(fullK, plan.baseK, plan);
}

// E=1 keeps the original search above. Only multi-wave grouped work is refined.
bool DirectDenseGroupsFit(const Conv3dBpInputV2RunInfo& run, const Resources& resources, const Plan& plan)
{
    const uint64_t ci = run.dedy_cout / run.groups;
    const uint64_t co = run.dedx_cin / run.groups;
    const uint64_t e = plan.enlarge;
    const uint64_t c = e * co;
    const uint64_t k = Ops::Base::CeilAlign<uint64_t>(e * ci, kBlock);
    const uint64_t n = Ops::Base::CeilAlign<uint64_t>(c * run.kernel_w, kBlock);
    const uint64_t m = plan.baseM;
    const uint64_t w = plan.singleCoreM;
    if (e <= 1U || e > std::min<uint64_t>(kBlock, run.groups) || c * run.kernel_w > 1024U || plan.channels != c ||
        plan.fullK != k || plan.baseN != n || plan.nDim != 1U || plan.ka != k || plan.kb != k || plan.residency != 3U ||
        plan.baseK == 0U || k % plan.baseK != 0U || m == 0U || m > 16384U || w == 0U || w > 65520U ||
        k * n > UINT16_MAX || n * 15U + 7U > UINT16_MAX || ci * n + co * run.kernel_w >= (1U << 20U) ||
        ci * co * run.kernel_w >= (1ULL << 40U)) {
        return false;
    }
    const uint64_t pBytes = Ops::Base::CeilAlign<uint64_t>(4U * m * n, 32U);
    const uint64_t yBytes = Ops::Base::CeilAlign<uint64_t>(2U * c * Ops::Base::CeilAlign<uint64_t>(w, kBlock), 32U);
    const uint64_t packBytes = Ops::Base::CeilAlign<uint64_t>(2U * k * n, 32U);
    const uint64_t ub = 2U * pBytes + 2U * yBytes + Ops::Base::CeilAlign<uint64_t>(4U * c, 32U) + 2U * packBytes +
                        kVectorBytes;
    return ub <= std::min<uint64_t>(253952U, resources.ub) && 2U * (m + n) * k <= resources.l1 &&
           4U * m * plan.baseK <= resources.l0a && 4U * n * plan.baseK <= resources.l0b && 4U * m * n <= resources.l0c;
}

long double DirectDenseGroupScore(const Conv3dBpInputV2RunInfo& run, bool bias, const Resources& resources,
                                  const Plan& plan)
{
    const uint64_t tasks = DirectDenseTasks(run, plan.mDim, plan.nDim, plan.enlarge);
    const uint64_t blocks = std::min<uint64_t>(tasks, std::min<uint64_t>(kMaxCores, resources.cores));
    const uint64_t waves = Ops::Base::CeilDiv(tasks, blocks);
    const bool dual = tasks <= blocks;
    const uint64_t ci = run.dedy_cout / run.groups, co = run.dedx_cin / run.groups;
    const uint64_t c = plan.channels, w = plan.singleCoreM, k = plan.fullK;
    const uint64_t stride = run.stride_w, kw = run.kernel_w;
    const uint64_t laneC = dual ? Ops::Base::CeilDiv(c, 2UL) : c;
    const uint64_t phase = std::min(w, stride);
    const uint64_t vectors = w / (64U * stride) * stride + std::min(w % (64U * stride), stride);
    const uint64_t taps = Ops::Base::CeilDiv(w, 64U * stride) * kw;
    const long double matrix = static_cast<long double>(plan.baseM) * plan.baseN;
    const long double gm = 2.0L * plan.baseM * plan.enlarge * ci +
                           (plan.enlarge == 1U ? 2.0L * ci * c * kw : 2.0L * plan.enlarge * ci * co * kw);
    const long double pack = plan.enlarge > 1U ? 14.0L * k * plan.baseN / 128.0L + 32.0L : 0.0L;
    return waves * (2.0L * matrix * k / 8192.0L + gm / 128.0L + 4.0L * matrix * (dual ? 2U : 1U) / 128.0L +
                    2.0L * c * w / 128.0L + (6U + 2U * bias) * laneC * vectors + 5U * laneC * taps + 8U * phase + 16U +
                    8U * (Ops::Base::CeilDiv<uint64_t>(k, plan.ka) + Ops::Base::CeilDiv<uint64_t>(k, plan.kb)) +
                    2.0L * k / plan.baseK + pack);
}

void RefineDirectDenseGroups(const Conv3dBpInputV2RunInfo& run, bool bias, const Resources& resources, Plan& plan)
{
    const uint64_t cores = std::min<uint64_t>(kMaxCores, resources.cores);
    if (run.groups <= 1 || DirectDenseTasks(run, plan.mDim, plan.nDim) <= cores) {
        return;
    }
    const uint64_t ci = run.dedy_cout / run.groups, co = run.dedx_cin / run.groups;
    const uint64_t eMax = std::min<uint64_t>(
        run.groups, std::lcm(kBlock / std::gcd<uint64_t>(ci, kBlock), kBlock / std::gcd<uint64_t>(co, kBlock)));
    const uint64_t baseK = Ops::Base::CeilAlign<uint64_t>(ci, kBlock);
    const uint64_t baseN = Ops::Base::CeilAlign<uint64_t>(co * run.kernel_w, kBlock);
    const uint64_t ubLimit = std::min<uint64_t>(253952U, resources.ub);
    const uint64_t receptive = uint64_t(run.kernel_w - 1) * run.dilation_w;
    long double best = 0.95L * DirectDenseGroupScore(run, bias, resources, plan);
    for (uint64_t e = 2U; e <= eMax; ++e) {
        const uint64_t c = e * co;
        const uint64_t k = Ops::Base::CeilAlign<uint64_t>(e * ci, kBlock);
        const uint64_t n = Ops::Base::CeilAlign<uint64_t>(c * run.kernel_w, kBlock);
        if (c * run.kernel_w > 1024U || 4U * k * n > 5U * e * baseK * baseN) {
            continue;
        }
        const uint64_t maxTile = std::min<uint64_t>(65520U, std::min<uint64_t>(run.dedx_w, ubLimit / (4U * c)));
        for (uint64_t ordinal = 0U; ordinal <= maxTile / kBlock; ++ordinal) {
            const uint64_t tile = ordinal == 0U ? maxTile : ordinal * kBlock;
            if (tile == 0U) {
                continue;
            }
            const uint64_t m = Ops::Base::CeilAlign<uint64_t>(
                std::min<uint64_t>(run.dedy_w, (tile - 1U + receptive) / run.stride_w + 1U), kBlock);
            const uint64_t mDim = Ops::Base::CeilDiv<uint64_t>(run.dedx_w, tile);
            const uint64_t tasks = DirectDenseTasks(run, mDim, 1U, e);
            if (tasks == 0U) {
                continue;
            }
            const uint64_t k0Max = std::min(k, std::min(resources.l0a / (4U * m), resources.l0b / (4U * n)));
            for (uint64_t k0 = kBlock; k0 <= k0Max; k0 += kBlock) {
                if (k % k0 != 0U) {
                    continue;
                }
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
                candidate.residency = 3U;
                candidate.enlarge = e;
                SetSegments(k, k0, candidate);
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
    }
}

bool AdmitDirectDenseMultiWave(const Conv3dBpInputV2RunInfo& run)
{
    constexpr uint64_t kComputeResidentChannels = 48U * kBlock;
    return static_cast<uint64_t>(run.dedy_cout) >= kComputeResidentChannels || (run.kernel_w == 1 && run.dedx_cin == 1);
}

bool RefinePersistentL0(const Conv3dBpInputV2RunInfo& run, const Resources& resources, const Plan& reference,
                        Plan& plan)
{
    const uint64_t work = static_cast<uint64_t>(run.batch_n) * reference.nDim * reference.mDim;
    const uint64_t available = resources.cores;
    if (reference.nDim != 2U || work == 0U || work > available) {
        return false;
    }
    const uint64_t q = run.kernel_w / run.stride_w;
    const uint64_t width = run.dedy_w + q - 1U;
    auto measure = [&](const Plan& candidate, std::array<uint64_t, 7>& metrics) {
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
            const uint64_t n = nIndex * kBlock;
            if (u >= width || n >= static_cast<uint64_t>(run.dedx_cin)) {
                return false;
            }
            const uint64_t currentWidth = std::min<uint64_t>(candidate.singleCoreM, width - u);
            const uint64_t currentChannels = std::min<uint64_t>(kBlock, run.dedx_cin - n);
            const uint64_t alignedWidth = Ops::Base::CeilAlign<uint64_t>(currentWidth, kBlock);
            const uint64_t high = std::min<uint64_t>(run.dedy_w, u + alignedWidth);
            const uint64_t low = u > q - 1U ? u - (q - 1U) : 0U;
            const uint64_t validWidth = high > low ? high - low : 0U;
            metrics[0] = std::max(
                metrics[0],
                Ops::Base::CeilDiv(currentWidth, static_cast<uint64_t>(candidate.baseM)) * run.stride_w *
                    Ops::Base::CeilDiv(static_cast<uint64_t>(candidate.fullK), static_cast<uint64_t>(candidate.baseK)));
            metrics[1] = std::max(metrics[1], 2U * alignedWidth * kBlock * candidate.fullK * run.stride_w);
            metrics[2] = std::max(metrics[2], 32U * (candidate.singleCoreM + q - 1U));
            metrics[3] = std::max(metrics[3], 2U * currentChannels * validWidth);
        }
        metrics[4] = tasks * 32U * (q - 1U);
        metrics[5] = tasks * run.stride_w * kBlock * candidate.fullK * 2U;
        metrics[6] = tasks;
        return true;
    };
    std::array<uint64_t, 7> referenceMetrics{};
    if (!measure(reference, referenceMetrics)) {
        return false;
    }
    bool found = false;
    std::array<uint64_t, 9> best{};
    for (uint64_t baseM = kBlock; baseM <= 256U; baseM += kBlock) {
        for (uint64_t stripe = baseM; stripe <= kMaxLoadWidth - q + 1U; stripe += baseM) {
            const uint64_t mDim = Ops::Base::CeilDiv(width, stripe);
            const uint64_t tasks = static_cast<uint64_t>(run.batch_n) * reference.nDim * mDim;
            if (tasks > available || !OriginalFits(run, resources, false, kAllPhases, baseM, reference.fullK, stripe)) {
                continue;
            }
            Plan candidate = reference;
            candidate.baseM = baseM;
            candidate.baseK = reference.fullK;
            candidate.singleCoreM = stripe;
            candidate.mDim = mDim;
            candidate.coreNum = tasks;
            candidate.residency = kAllPhases;
            SetSegments(candidate.fullK, candidate.baseK, candidate);
            std::array<uint64_t, 7> metrics{};
            if (!measure(candidate, metrics) || 4U * metrics[0] > 3U * referenceMetrics[0] ||
                4U * metrics[1] > 5U * referenceMetrics[1] || 4U * metrics[2] > 5U * referenceMetrics[2] ||
                4U * metrics[3] > 5U * referenceMetrics[3]) {
                continue;
            }
            const std::array<uint64_t, 9> rank{metrics[0],
                                               metrics[1],
                                               metrics[2],
                                               metrics[4],
                                               metrics[5],
                                               metrics[6],
                                               UINT64_MAX - candidate.baseK,
                                               UINT64_MAX - baseM,
                                               stripe};
            if (!found || rank < best) {
                found = true;
                best = rank;
                plan = candidate;
            }
        }
    }
    return found;
}

bool HasZeroTransposeOutputPadding(const gert::TilingContext* context)
{
    const auto* attrs = context->GetAttrs();
    const auto* padding = attrs == nullptr ?
                              nullptr :
                              attrs->GetAttrPointer<gert::ContinuousVector>(kTransposeOutputPaddingIndex);
    if (padding == nullptr || padding->GetSize() != 5U || padding->GetData() == nullptr) {
        return false;
    }
    const auto* values = static_cast<const int64_t*>(padding->GetData());
    for (size_t dim = 0U; dim < 5U; ++dim) {
        if (values[dim] != 0) {
            return false;
        }
    }
    return true;
}

bool SegmentedProduct(uint64_t left, uint64_t right, uint64_t& result)
{
    if (right != 0U && left > UINT64_MAX / right) {
        return false;
    }
    result = left * right;
    return true;
}

uint64_t SegmentedCost(uint64_t left, uint64_t right)
{
    uint64_t result = 0U;
    return SegmentedProduct(left, right, result) ? result : UINT64_MAX;
}

bool IsSegmentedDepthwise(const Conv3dBpInputV2RunInfo& run, bool bias)
{
    if (bias || !IsDepthwise(run) || run.batch_n < 1 || run.groups < 1 || run.dedy_w < 1 || run.dedx_w < 1 ||
        run.kernel_w < 1 || run.stride_w < 1 || run.stride_w > 63 || run.dilation_w != 1 || run.pad_l < 0 ||
        run.pad_r < 0) {
        return false;
    }
    const int64_t wi = run.dedy_w;
    const int64_t kw = run.kernel_w;
    const int64_t stride = run.stride_w;
    if (wi - 1 > (INT64_MAX - kw) / stride) {
        return false;
    }
    const int64_t extent = (wi - 1) * stride + kw;
    if (run.pad_l >= extent || run.pad_r >= extent - run.pad_l || extent - run.pad_l - run.pad_r != run.dedx_w) {
        return false;
    }
    // Byte offsets and scalar signed halo coordinates are checked separately from ranking costs.
    uint64_t nc = 0U;
    uint64_t elements = 0U;
    if (!SegmentedProduct(run.batch_n, run.groups, nc)) {
        return false;
    }
    for (uint64_t width : {uint64_t(run.dedy_w), uint64_t(run.dedx_w)}) {
        if (!SegmentedProduct(nc, width, elements) || elements > uint64_t(INT64_MAX) / sizeof(uint16_t)) {
            return false;
        }
    }
    return SegmentedProduct(run.groups, run.kernel_w, elements) && elements <= uint64_t(INT64_MAX) / sizeof(uint16_t);
}

bool SegmentedFits(const Conv3dBpInputV2RunInfo& run, const Resources& resources, uint64_t m, uint64_t cap)
{
    if (m < kBlock || m > 256U || m % kBlock != 0U || cap == 0U || cap > kSegmentCapacity) {
        return false;
    }
    const uint64_t a1 = 32U * (m + cap - 1U);
    const uint64_t b1 = 1024U * cap;
    const uint64_t l0a = 2U * Ops::Base::CeilAlign<uint64_t>(32U * m * cap, 512U);
    const uint64_t l0b = 2U * Ops::Base::CeilAlign<uint64_t>(512U * cap, 512U);
    const uint64_t l0c = Ops::Base::CeilAlign<uint64_t>(64U * m, 1024U);
    const uint64_t row = Ops::Base::CeilAlign<uint64_t>(uint64_t(run.stride_w) * m, 128U);
    const uint64_t aiv0 = 2U * (32U * run.stride_w * m + 34U * row);
    const uint64_t aiv1 = 1024U * cap + kVectorBytes;
    const uint64_t ub = std::min(resources.ub, kSegmentedUbBytes);
    return a1 + b1 <= resources.l1 && l0a <= resources.l0a && l0b <= resources.l0b && l0c <= resources.l0c &&
           aiv0 <= ub && aiv1 <= ub && uint64_t(run.stride_w) * kBlock * m <= 65536U;
}

uint64_t SegmentedPhaseBoundary(uint64_t stride, uint64_t active, uint64_t pad, uint64_t groups, uint64_t group)
{
    if (group == 0U) {
        return 0U;
    }
    if (group == groups) {
        return stride;
    }
    const uint64_t ordinal = Ops::Base::CeilDiv(group * active, groups);
    if (active == stride) {
        return ordinal;
    }
    const uint64_t first = (stride - pad % stride) % stride;
    const uint64_t wrapped = first + active > stride ? first + active - stride : 0U;
    return ordinal < wrapped ? ordinal : first + ordinal - wrapped;
}

bool SegmentedParallelFits(const Conv3dBpInputV2RunInfo& run, const Resources& resources, const Plan& plan,
                           uint64_t width)
{
    const uint64_t m = plan.baseM;
    const uint64_t pitch = Ops::Base::CeilAlign<uint64_t>(width, 16U);
    const uint64_t row = Ops::Base::CeilAlign<uint64_t>(m * pitch, 128U);
    return SegmentedFits(run, resources, m, plan.ka) && width != 0U && width <= uint64_t(run.stride_w) &&
           16U * m * width <= 65536U && 2U * (32U * width * m + 34U * row) <= std::min(resources.ub, kSegmentedUbBytes);
}

void RefineSegmentedParallel(const Conv3dBpInputV2RunInfo& run, const Resources& resources, Plan& plan)
{
    const uint64_t stride = run.stride_w;
    const uint64_t active = std::min(uint64_t(run.kernel_w), stride);
    uint64_t tasks = 0U;
    if (active < 8U || uint64_t(run.dedx_w) <= stride || !SegmentedProduct(plan.mDim, plan.nDim, tasks) ||
        !SegmentedProduct(tasks, run.batch_n, tasks) || tasks == 0U || resources.cores / tasks < 2U) {
        return;
    }
    const uint64_t limit = std::min(active, resources.cores / tasks);
    bool found = false;
    std::array<uint64_t, 3> best{};
    for (uint64_t groups = 2U; groups <= limit; ++groups) {
        uint64_t width = 0U;
        uint64_t previous = 0U;
        for (uint64_t group = 1U; group <= groups; ++group) {
            const uint64_t boundary = SegmentedPhaseBoundary(stride, active, run.pad_l, groups, group);
            width = std::max(width, boundary - previous);
            previous = boundary;
        }
        if (!SegmentedParallelFits(run, resources, plan, width)) {
            continue;
        }
        const std::array<uint64_t, 3> rank{Ops::Base::CeilDiv(active, groups),
                                           Ops::Base::CeilAlign<uint64_t>(width, 16U), groups};
        if (!found || rank < best) {
            found = true;
            best = rank;
            plan.phaseGroups = static_cast<uint32_t>(groups);
            plan.phaseWidth = static_cast<uint32_t>(width);
            plan.coreNum = static_cast<uint32_t>(tasks * groups);
        }
    }
}

bool BuildSegmentedDepthwise(const Conv3dBpInputV2RunInfo& run, bool bias, const Resources& resources, Plan& plan)
{
    if (!IsSegmentedDepthwise(run, bias) || resources.cores == 0U) {
        return false;
    }
    const uint64_t stride = run.stride_w;
    const uint64_t width = Ops::Base::CeilDiv<uint64_t>(run.dedx_w, stride);
    const uint64_t nDim = Ops::Base::CeilDiv<uint64_t>(run.groups, kBlock);
    const uint64_t maxQ = Ops::Base::CeilDiv<uint64_t>(run.kernel_w, stride);
    const uint64_t padPhase = uint64_t(run.pad_l) % stride;
    bool found = false;
    std::array<uint64_t, 6> best{};
    for (uint64_t m = kBlock; m <= 256U; m += kBlock) {
        const uint64_t cap = std::min({maxQ, uint64_t(run.dedy_w) + m - 1U, uint64_t(kSegmentCapacity),
                                       resources.l0a / (64U * m), resources.l0b / 1024U});
        if (!SegmentedFits(run, resources, m, cap)) {
            continue;
        }
        const uint64_t mDim = Ops::Base::CeilDiv(width, m);
        uint64_t tasks = 0U;
        if (mDim > UINT32_MAX || nDim > UINT32_MAX || !SegmentedProduct(nDim, mDim, tasks) ||
            !SegmentedProduct(tasks, run.batch_n, tasks) || tasks == 0U) {
            continue;
        }
        const uint64_t cores = std::min(tasks, resources.cores);
        const uint64_t waves = Ops::Base::CeilDiv(tasks, cores);
        uint64_t segments = 0U;
        for (uint64_t r = 0U; r < std::min(stride, uint64_t(run.dedx_w)); ++r) {
            const uint64_t k0 = (r + padPhase) % stride;
            if (k0 < uint64_t(run.kernel_w)) {
                const uint64_t q = 1U + (uint64_t(run.kernel_w) - 1U - k0) / stride;
                segments += Ops::Base::CeilDiv(std::min(q, uint64_t(run.dedy_w) + m - 1U), cap);
            }
        }
        const uint64_t work = SegmentedCost(tasks, segments);
        const std::array<uint64_t, 6> rank{SegmentedCost(waves, segments),
                                           SegmentedCost(waves, stride * m),
                                           SegmentedCost(work, 512U * m * cap),
                                           SegmentedCost(work, 32U * (m + cap - 1U) + 2080U * cap),
                                           tasks,
                                           UINT64_MAX - m};
        if (!found || rank < best) {
            found = true;
            best = rank;
            plan = Plan{};
            plan.segmentedDepthwise = true;
            plan.baseM = m;
            plan.baseK = kBlock * cap;
            plan.singleCoreM = m;
            plan.mDim = mDim;
            plan.nDim = nDim;
            plan.coreNum = cores;
            plan.ka = cap;
            plan.residency = kOnePhase;
            SetSegments(plan.baseK, plan.baseK, plan);
        }
    }
    if (found) {
        RefineSegmentedParallel(run, resources, plan);
    }
    return found;
}

bool SegmentedPlanContract(const Conv3dBpInputV2RunInfo& run, bool bias, const Resources& resources, const Plan& plan)
{
    if (plan.phaseGroups > 1U) {
        uint64_t baseTasks = 0U;
        if (!SegmentedProduct(plan.mDim, plan.nDim, baseTasks) ||
            !SegmentedProduct(baseTasks, run.batch_n, baseTasks)) {
            return false;
        }
        Plan serial = plan;
        serial.phaseGroups = 1U;
        serial.phaseWidth = 0U;
        serial.coreNum = static_cast<uint32_t>(std::min(baseTasks, resources.cores));
        if (!SegmentedPlanContract(run, bias, resources, serial)) {
            return false;
        }
        RefineSegmentedParallel(run, resources, serial);
        return serial.phaseGroups == plan.phaseGroups && serial.phaseWidth == plan.phaseWidth &&
               serial.coreNum == plan.coreNum;
    }
    uint64_t tasks = 0U;
    return IsSegmentedDepthwise(run, bias) && plan.mode == Mode::PHASED && !plan.coarse && !plan.persistL0 &&
           plan.residency == kOnePhase && plan.baseN == kBlock && plan.baseK == kBlock * plan.ka &&
           plan.fullK == plan.baseK && plan.kSegments == 1U && plan.kTail == plan.baseK &&
           plan.singleCoreM == plan.baseM && SegmentedFits(run, resources, plan.baseM, plan.ka) &&
           plan.mDim ==
               Ops::Base::CeilDiv<uint64_t>(Ops::Base::CeilDiv<uint64_t>(run.dedx_w, run.stride_w), plan.baseM) &&
           plan.nDim == Ops::Base::CeilDiv<uint64_t>(run.groups, kBlock) &&
           SegmentedProduct(plan.mDim, plan.nDim, tasks) && SegmentedProduct(tasks, run.batch_n, tasks) &&
           plan.coreNum != 0U && plan.coreNum == std::min(tasks, resources.cores);
}

bool IsExpandedDense(const Conv3dBpInputV2RunInfo& run, bool bias)
{
    if (!bias || run.groups != 1 || IsDepthwise(run) || run.batch_n < 1 || run.dedy_w < 1 || run.dedx_w < 1 ||
        run.dedy_cout < 1 || run.dedy_cout > 768 || run.dedx_cin < 1 || run.dedx_cin > 768 || run.stride_w < 1 ||
        run.stride_w > 63 || run.kernel_w < 1 || run.kernel_w % run.stride_w != 0 || run.dilation_w != 1 ||
        run.pad_l < 0 || run.pad_r < 0) {
        return false;
    }
    const int64_t wi = run.dedy_w;
    const int64_t kw = run.kernel_w;
    const int64_t stride = run.stride_w;
    if (wi - 1 > (INT64_MAX - kw) / stride) {
        return false;
    }
    const int64_t extent = (wi - 1) * stride + kw;
    if (run.pad_l >= extent || run.pad_r >= extent - run.pad_l || extent - run.pad_l - run.pad_r != run.dedx_w) {
        return false;
    }
    uint64_t elements = 0U;
    for (const auto& shape :
         {std::array<uint64_t, 3>{uint64_t(run.batch_n), uint64_t(run.dedy_cout), uint64_t(wi)},
          std::array<uint64_t, 3>{uint64_t(run.batch_n), uint64_t(run.dedx_cin), uint64_t(run.dedx_w)},
          std::array<uint64_t, 3>{uint64_t(run.dedy_cout), uint64_t(run.dedx_cin), uint64_t(kw)}}) {
        if (!SegmentedProduct(shape[0], shape[1], elements) || !SegmentedProduct(elements, shape[2], elements) ||
            elements > uint64_t(INT64_MAX) / sizeof(uint16_t)) {
            return false;
        }
    }
    return true;
}

bool DenseSegmentedFits(const Resources& resources, uint64_t m, uint64_t channels, uint64_t cap, uint64_t baseK,
                        uint64_t phases)
{
    const uint64_t a1 = Ops::Base::CeilAlign<uint64_t>(2U * channels * (m + cap - 1U), kDataBlockBytes);
    const uint64_t b1 = 2U * channels * cap * kBlock;
    const uint64_t row = m * kBlock;
    const uint64_t bank = Ops::Base::CeilAlign<uint64_t>(
        6U * phases * kBlock * m + 2U * kBlock * row + kBlock * sizeof(float), kDataBlockBytes);
    const uint64_t ub = std::min(resources.ub, kSegmentedUbBytes);
    return (m == 32U || m == 16U) && channels != 0U && channels <= 768U && channels % kBlock == 0U && cap != 0U &&
           cap <= kSegmentCapacity && baseK != 0U && baseK <= kMaxMmadK && phases != 0U && phases <= 8U &&
           a1 + 2U * b1 <= resources.l1 && 4U * m * baseK <= resources.l0a && 4U * kBlock * baseK <= resources.l0b &&
           4U * m * kBlock <= resources.l0c && b1 <= ub &&
           2U * bank + Ops::Base::CeilAlign<uint64_t>(2U * row, kDataBlockBytes) <= ub;
}

bool BuildSegmentedDense(const Conv3dBpInputV2RunInfo& run, bool bias, const Resources& resources, Plan& plan)
{
    if (!IsExpandedDense(run, bias) || resources.cores == 0U) {
        return false;
    }
    const uint64_t channels = Ops::Base::CeilAlign<uint64_t>(run.dedy_cout, kBlock);
    const uint64_t stride = run.stride_w;
    const uint64_t phases = std::min(stride, uint64_t(8U));
    const uint64_t dDim = Ops::Base::CeilDiv(std::min(stride, uint64_t(run.dedx_w)), phases);
    const uint64_t nDim = Ops::Base::CeilDiv<uint64_t>(run.dedx_cin, kBlock);
    const uint64_t width = Ops::Base::CeilDiv<uint64_t>(run.dedx_w, stride);
    for (uint64_t m : {32U, 16U}) {
        const uint64_t kLimit = std::min(
            {uint64_t(kMaxMmadK), resources.l0a / (4U * m), resources.l0b / (4U * kBlock)});
        for (uint64_t cap = std::min<uint64_t>(run.kernel_w / stride, kSegmentCapacity); cap != 0U; --cap) {
            const uint64_t channelTile = std::min(channels, kLimit / (kBlock * cap) * kBlock);
            const uint64_t baseK = channelTile * cap;
            if (!DenseSegmentedFits(resources, m, channels, cap, baseK, phases)) {
                continue;
            }
            const uint64_t mDim = Ops::Base::CeilDiv(width, m);
            uint64_t tasks = 0U;
            if (mDim > UINT32_MAX || !SegmentedProduct(mDim, nDim, tasks) || !SegmentedProduct(tasks, dDim, tasks) ||
                !SegmentedProduct(tasks, run.batch_n, tasks) || tasks == 0U) {
                return false;
            }
            plan = Plan{};
            plan.segmentedDense = true;
            plan.baseM = static_cast<uint32_t>(m);
            plan.singleCoreM = plan.baseM;
            plan.baseK = static_cast<uint32_t>(baseK);
            plan.channels = static_cast<uint32_t>(channels);
            plan.ka = static_cast<uint32_t>(cap);
            plan.kb = static_cast<uint32_t>(stride);
            plan.mDim = static_cast<uint32_t>(mDim);
            plan.nDim = static_cast<uint32_t>(nDim);
            plan.phaseGroups = static_cast<uint32_t>(dDim);
            plan.phaseWidth = static_cast<uint32_t>(phases);
            plan.coreNum = static_cast<uint32_t>(std::min(tasks, resources.cores));
            plan.residency = kOnePhase;
            return SetSegments(channels * cap, baseK, plan);
        }
    }
    return false;
}

bool DenseSegmentedPlanContract(const Conv3dBpInputV2RunInfo& run, bool bias, const Resources& resources,
                                const Plan& plan)
{
    Plan expected{};
    return BuildSegmentedDense(run, bias, resources, expected) && plan.mode == Mode::PHASED &&
           !plan.segmentedDepthwise && !plan.coarse && !plan.persistL0 && plan.enlarge == 1U &&
           plan.residency == expected.residency && plan.baseM == expected.baseM && plan.baseN == expected.baseN &&
           plan.baseK == expected.baseK && plan.singleCoreM == expected.singleCoreM &&
           plan.channels == expected.channels && plan.ka == expected.ka && plan.kb == expected.kb &&
           plan.mDim == expected.mDim && plan.nDim == expected.nDim && plan.phaseGroups == expected.phaseGroups &&
           plan.phaseWidth == expected.phaseWidth && plan.coreNum == expected.coreNum && plan.fullK == expected.fullK &&
           plan.kSegments == expected.kSegments && plan.kTail == expected.kTail;
}

bool PlanContract(const Conv3dBpInputV2RunInfo& run, bool bias, const Resources& resources, const Plan& plan)
{
    if (plan.segmentedDense) {
        return DenseSegmentedPlanContract(run, bias, resources, plan);
    }
    if (plan.segmentedDepthwise) {
        return SegmentedPlanContract(run, bias, resources, plan);
    }
    const bool dense = !IsDepthwise(run);
    const uint64_t work = plan.mode == Mode::DIRECT_DENSE ? DirectDenseTasks(run, plan.mDim, plan.nDim, plan.enlarge) :
                                                            static_cast<uint64_t>(run.batch_n) * plan.mDim * plan.nDim;
    if (plan.baseM == 0U || plan.baseN == 0U || plan.baseK == 0U || plan.singleCoreM == 0U || plan.mDim == 0U ||
        plan.nDim == 0U || plan.coreNum == 0U || plan.fullK == 0U || plan.kSegments == 0U || plan.kTail == 0U ||
        plan.kTail > plan.baseK || plan.coreNum > work || plan.coreNum > resources.cores ||
        static_cast<uint64_t>(plan.kSegments - 1U) * plan.baseK + plan.kTail != plan.fullK) {
        return false;
    }
    if (plan.mode == Mode::DIRECT_DENSE) {
        return dense && !plan.persistL0 && run.groups > 0 && run.dedy_cout % run.groups == 0 &&
               run.dedx_cin % run.groups == 0 &&
               plan.fullK ==
                   Ops::Base::CeilAlign<uint64_t>(uint64_t(run.dedy_cout / run.groups) * plan.enlarge, kBlock) &&
               work != 0U && plan.channels != 0U && plan.ka != 0U && plan.kb != 0U &&
               (plan.enlarge == 1U || DirectDenseGroupsFit(run, resources, plan));
    }
    return (!plan.persistL0 || (!bias && !dense && !plan.coarse && plan.residency == kAllPhases)) &&
           (dense ? run.groups == 1 : IsDepthwise(run));
}

bool Serialize(const Conv3dBpInputV2RunInfo& run, bool bias, const Plan& plan,
               optiling::Conv3DBackpropInputArch35TilingData& data)
{
    const bool directDense = plan.mode == Mode::DIRECT_DENSE;
    const bool dense = !IsDepthwise(run);
    const bool dualAiv = directDense && DirectDenseTasks(run, plan.mDim, plan.nDim, plan.enlarge) <= plan.coreNum;
    const uint64_t q = (plan.segmentedDepthwise || plan.segmentedDense) ? plan.ka : run.kernel_w / run.stride_w;
    const uint64_t baseN = plan.baseN;
    uint64_t singleCoreCout = dense ? run.dedy_cout : kBlock;
    uint64_t singleCoreCin = baseN;
    uint64_t stepKa = q;
    uint64_t stepKb = run.stride_w;
    uint64_t woExpand = run.dedy_w;
    uint64_t al1 = 1U;
    uint64_t bl1 = 2U;
    if (plan.segmentedDense) {
        singleCoreCout = plan.channels;
    }
    if (directDense) {
        singleCoreCout = plan.ka;
        singleCoreCin = plan.channels;
        stepKa = plan.ka / plan.baseK;
        stepKb = plan.kb / plan.baseK;
        woExpand = plan.baseM;
        al1 = (plan.residency & 1U) != 0U ? 1U : 2U;
        bl1 = (plan.residency & 2U) != 0U ? 1U : 2U;
        if (plan.enlarge > 1U) {
            const uint64_t ci = uint64_t(run.dedy_cout / run.groups) * plan.enlarge;
            const uint64_t co = uint64_t(run.dedx_cin / run.groups) * plan.enlarge;
            data.set_group(Ops::Base::CeilDiv<uint64_t>(run.groups, plan.enlarge));
            data.set_cinG(co);
            data.set_coutG(ci);
            data.set_cin1G(Ops::Base::CeilDiv<uint64_t>(co, kBlock));
            data.set_cout1G(Ops::Base::CeilDiv<uint64_t>(ci, kBlock));
        }
    }
    const uint64_t values[] = {baseN, plan.fullK, singleCoreCout, singleCoreCin, stepKa, stepKb, woExpand, al1, bl1};
    if (std::any_of(std::begin(values), std::end(values), [](uint64_t value) { return value > UINT32_MAX; })) {
        return false;
    }
    data.set_batchDim(run.batch_n);
    data.set_groupDim(directDense ? Ops::Base::CeilDiv<uint64_t>(run.groups, plan.enlarge) : 1U);
    data.set_mDim(plan.mDim);
    data.set_kDim(1U);
    data.set_nDim(plan.nDim);
    data.set_dDim(plan.phaseGroups);
    data.set_coreNum(plan.coreNum);
    data.set_al0Pbuffer(plan.coarse ? 1U : 2U);
    data.set_bl0Pbuffer(plan.coarse ? 1U : 2U);
    data.set_cl0Pbuffer(1U);
    data.set_al1Pbuffer(al1);
    data.set_bl1Pbuffer(bl1);
    data.set_iterateOrder(1U);
    data.set_c0(kBlock);
    data.set_c0BitsA(4U);
    data.set_c0BitsB(4U);
    data.set_enlarge(directDense ? plan.enlarge : (!dense ? kBlock : 1U));
    data.set_hf32Flag(0U);
    data.set_initOutputFlag(0U);
    data.set_isBiasFullLoad(bias ? 1U : 0U);
    data.set_enableVecTrans(0U);
    data.set_enableFullLoad(plan.residency);
    data.set_quantMode0(0U);
    data.set_singleCoreGroup(plan.segmentedDense || plan.phaseGroups > 1U ? plan.phaseWidth : (dense ? 1U : kBlock));
    data.set_singleCoreCout(singleCoreCout);
    data.set_singleCoreCin(singleCoreCin);
    data.set_singleCoreDin(1U);
    data.set_baseM(plan.baseM);
    data.set_baseK(plan.baseK);
    data.set_baseN(baseN);
    data.set_stepKa(stepKa);
    data.set_stepKb(stepKb);
    data.set_singleIterateDk(1U);
    data.set_singleCoreBatch(1U);
    data.set_singleCoreM(plan.singleCoreM);
    data.set_enRelu0(0U);
    data.set_kSegment(plan.kSegments);
    data.set_kSegmentTail(plan.kTail);
    data.set_kValueSegment(plan.fullK);
    data.set_enableSplitK(false);
    data.set_useUbAccumForSplitK(false);
    data.set_offsetX(0);
    data.set_kSCoutFullLoad(0U);
    data.set_kSUseWorkSpace(0U);
    data.set_khDilation(1U);
    data.set_kwDilation(directDense ? run.dilation_w : q);
    data.set_hoExpand(1U);
    data.set_woExpand(woExpand);
    data.set_dkHkWk(directDense ? run.kernel_w : q);
    data.set_hkWk(directDense ? run.kernel_w : q);
    data.set_fixedShiftVal(0U);
    data.set_dualOutput(0U);
    data.set_enRelu1(0U);
    data.set_quantMode1(0U);
    data.set_loadB1FractalZ(0U);
    data.set_enableLocalW(0U);
    uint8_t reserved[4]{};
    reserved[0] = kVersion;
    reserved[1] = static_cast<uint8_t>(plan.mode);
    reserved[2] = plan.residency;
    reserved[3] = static_cast<uint8_t>(
        (bias ? kBiasFlag : 0U) | (dense ? kDenseFlag : 0U) | (plan.coarse ? kCoarseFlag : 0U) |
        (plan.persistL0 ? kPersistL0Flag : 0U) | (dualAiv ? kDualAivFlag : 0U) |
        (plan.segmentedDepthwise ? kSegmentedDepthwiseFlag : 0U) |
        (plan.segmentedDepthwise && plan.phaseGroups > 1U ? kSegmentedParallelFlag : 0U) |
        (plan.segmentedDense ? kSegmentedDenseFlag : 0U));
    data.set_reserved(reserved);
    return true;
}

} // namespace

namespace Ops {
namespace NN {
namespace Conv {

Conv3DBackpropInputV2PolyphaseTiling::Conv3DBackpropInputV2PolyphaseTiling(gert::TilingContext* context,
                                                                           optiling::OpTypeV2 opType)
    : Conv3DDXV2InnerProductTiling(context)
{
    opType_ = opType;
}

bool Conv3DBackpropInputV2PolyphaseTiling::BuildPlan()
{
    const auto* compile = context_ == nullptr ? nullptr : context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>();
    if (compile == nullptr || compile->npuArch != NpuArch::DAV_3510 || !IsPolyphaseInput(context_, opType_, runInfo_) ||
        GetCVRation() < kAivPerAic) {
        return false;
    }
    const Resources resources = GetResources(platformInfo_, coreNum_);
    const bool transpose = opType_ == optiling::OpTypeV2::kConv3DTransposeV2;
    const bool depthwise = IsDepthwise(runInfo_);
    const bool strictDepthwise = IsStrictDepthwise(runInfo_, hasBiasFlag_);
    const bool strictDense = IsStrictDense(runInfo_);
    Plan plan{};

    if (depthwise) {
        if (transpose && !HasZeroTransposeOutputPadding(context_)) {
            return false;
        }
        if (strictDepthwise && BuildOriginal(runInfo_, resources, false, plan)) {
            Plan persistent{};
            if (transpose && RefinePersistentL0(runInfo_, resources, plan, persistent)) {
                plan = persistent;
                plan.persistL0 = true;
            }
            plan.mode = Mode::PHASED;
        } else if (transpose && BuildSegmentedDepthwise(runInfo_, hasBiasFlag_, resources, plan)) {
            plan.mode = Mode::PHASED;
        } else {
            return false;
        }
    } else if (transpose) {
        Plan direct{};
        const bool directBuilt = BuildDirectDense(runInfo_, resources, direct);
        if (directBuilt) {
            RefineDirectDenseGroups(runInfo_, hasBiasFlag_, resources, direct);
        }
        const uint64_t tasks = DirectDenseTasks(runInfo_, direct.mDim, direct.nDim, direct.enlarge);
        const bool singleWave = directBuilt && tasks <= direct.coreNum;
        const bool boundedDirect = !hasBiasFlag_ && strictDense &&
                                   static_cast<uint64_t>(runInfo_.dedy_cout) >= 6U * kBlock &&
                                   static_cast<uint64_t>(runInfo_.dedx_w) <= 16U * 1024U;
        const bool extended = runInfo_.batch_n > 1 || runInfo_.groups > 1;
        const bool admitted = directBuilt && (extended || AdmitDirectDenseMultiWave(runInfo_) || boundedDirect);
        if (directBuilt && (admitted || (singleWave && (!strictDense || !hasBiasFlag_)))) {
            plan = direct;
            plan.mode = Mode::DIRECT_DENSE;
        } else if (strictDense && hasBiasFlag_ && HasZeroTransposeOutputPadding(context_) &&
                   (BuildCoarse(runInfo_, resources, plan) || BuildOriginal(runInfo_, resources, true, plan))) {
            plan.mode = Mode::PHASED;
        } else if (HasZeroTransposeOutputPadding(context_) &&
                   BuildSegmentedDense(runInfo_, hasBiasFlag_, resources, plan)) {
            plan.mode = Mode::PHASED;
        } else {
            return false;
        }
    } else if ((strictDepthwise && BuildOriginal(runInfo_, resources, false, plan)) ||
               (strictDense && BuildOriginal(runInfo_, resources, true, plan))) {
        plan.mode = Mode::PHASED;
    } else {
        return false;
    }
    if (!PlanContract(runInfo_, hasBiasFlag_, resources, plan)) {
        return false;
    }
    if (!Serialize(runInfo_, hasBiasFlag_, plan, tilingData_)) {
        return false;
    }
    loadB2Condition_ = TPL_POLYPHASE;
    kernelSplitMode_ = TPL_NO_SPLIT_KERNEL;
    groupConvMode_ = TPL_GROUP_MODE_ORIGIN;
    loadB1Condition_ = TPL_GM_TO_L1;
    return true;
}

bool Conv3DBackpropInputV2PolyphaseTiling::IsCapable() { return BuildPlan(); }

ge::graphStatus Conv3DBackpropInputV2PolyphaseTiling::DoOpTiling() { return ge::GRAPH_SUCCESS; }

ge::graphStatus Conv3DBackpropInputV2PolyphaseTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

REGISTER_TILING_TEMPLATE("Conv3DBackpropInputV2", Conv3DBackpropInputV2PolyphaseTiling, 95);

} // namespace Conv
} // namespace NN
} // namespace Ops
