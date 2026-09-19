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

#include <util/math_util.h>
#include <utils/extern_math_util.h>
#include "conv/common/op_host/op_tiling/conv_platform_util.h"
#include "op_common/op_host/util/platform_util.h"

namespace {

constexpr size_t kYIndex = 0U;
constexpr size_t kTransposeXIndex = 1U;
constexpr size_t kTransposeFilterIndex = 2U;
constexpr size_t kBiasIndex = 3U;
constexpr size_t kOffsetWIndex = 4U;
constexpr size_t kOutputPaddingIndex = 5U;
constexpr size_t kOffsetXIndex = 6U;
constexpr size_t kEnableHf32Index = 7U;
constexpr uint32_t kTensorRank = 5U;
constexpr uint32_t kC0Bits = 4U;
constexpr uint8_t kIterateOrder = 1U;
constexpr uint64_t kBf16Bytes = sizeof(uint16_t);
constexpr uint64_t kL0cBytes = sizeof(float);
constexpr uint64_t kCoarseChannelTileStep = 16U;

static_assert((Conv3DPolyphaseContract::kCoarseFilterFlag &
               (Conv3DPolyphaseContract::kPostBiasFlag |
                Conv3DPolyphaseContract::kBankLocalLayoutFlag)) == 0U,
              "coarse filter flag must not overlap legacy flags");
static_assert(Conv3DPolyphaseContract::kAbiVersion == 2U,
              "legacy polyphase ABI must remain version 2");

using Ops::NN::Conv::PolyphaseNormalizedInput;
using Ops::NN::Conv::PolyphasePlan;
using Ops::NN::Conv::PolyphasePlatformSnapshot;
using Ops::NN::Conv::PolyphaseSearchStats;
using Ops::NN::Conv::PolyphaseShapeSnapshot;

struct PolyphaseSearchDomain {
    uint8_t branch = 0U;
    uint64_t batch = 0U;
    uint64_t groups = 0U;
    uint64_t xWidth = 0U;
    uint64_t stride = 0U;
    uint64_t q = 0U;
    uint64_t j = 0U;
    uint64_t alignedCout = 0U;
    uint64_t kCompact = 0U;
    uint64_t kStep = 0U;
    uint64_t nDim = 0U;
    uint64_t outputTiles = 0U;
    uint64_t phaseB1Bytes = 0U;
    uint64_t availableGroups = 0U;
};

template <typename ShapeT>
bool CopyShape(const ShapeT& source, PolyphaseShapeSnapshot& target)
{
    target = {};
    const size_t rank = source.GetDimNum();
    if (rank > kTensorRank) {
        return false;
    }
    target.rank = static_cast<uint32_t>(rank);
    for (size_t i = 0U; i < rank; ++i) {
        target.dims[i] = source.GetDim(i);
    }
    return true;
}

bool Matches(const PolyphaseShapeSnapshot& shape, const std::array<int64_t, kTensorRank>& expected)
{
    if (shape.rank != kTensorRank) {
        return false;
    }
    for (size_t i = 0U; i < expected.size(); ++i) {
        if (shape.dims[i] != expected[i]) {
            return false;
        }
    }
    return true;
}

bool MatchesOriginX(const PolyphaseShapeSnapshot& shape, ge::Format format, int64_t batch,
                    int64_t channels, int64_t width)
{
    if (format == ge::FORMAT_NCDHW) {
        return Matches(shape, {batch, channels, 1, 1, width});
    }
    return format == ge::FORMAT_NDHWC && Matches(shape, {batch, 1, 1, width, channels});
}

bool MatchesOriginFilter(const PolyphaseShapeSnapshot& shape, ge::Format format, int64_t xChannels,
                         int64_t yChannelsPerGroup, int64_t kernelWidth)
{
    if (format == ge::FORMAT_NCDHW) {
        return Matches(shape, {xChannels, yChannelsPerGroup, 1, 1, kernelWidth});
    }
    if (format == ge::FORMAT_NDHWC) {
        return Matches(shape, {xChannels, 1, 1, kernelWidth, yChannelsPerGroup});
    }
    if (format == ge::FORMAT_DHWCN) {
        return Matches(shape, {1, 1, kernelWidth, yChannelsPerGroup, xChannels});
    }
    return format == ge::FORMAT_NCHW && shape.rank == 4U &&
           shape.dims[0] == yChannelsPerGroup && shape.dims[1] == xChannels &&
           shape.dims[2] == 1 && shape.dims[3] == kernelWidth;
}

bool BuildSearchDomain(const PolyphaseNormalizedInput& input, const PolyphasePlatformSnapshot& platform,
                       PolyphaseSearchDomain& domain)
{
    domain = {};
    const auto& run = input.runInfo;
    if (run.batch_n <= 0 || run.dedy_cout <= 0 || run.dedx_cin <= 0 || run.groups <= 0 ||
        run.dedy_w <= 0 || run.dedx_w <= 0 || run.kernel_w <= 0 || run.stride_w <= 0 ||
        !Conv3DPolyphaseContract::IsSupportedStride(run.stride_w) ||
        run.kernel_w % run.stride_w != 0) {
        return false;
    }
    const bool depthwise = !input.hasBias && run.groups == run.dedy_cout && run.groups == run.dedx_cin &&
                           run.stride_w == 2 && run.kernel_w == 12;
    const bool dense = input.hasBias && run.groups == 1 && run.dedy_cout % Conv3DPolyphaseContract::kBaseN == 0 &&
                       run.dedy_cout == 2 * run.dedx_cin && run.stride_w >= 2 && run.stride_w <= 5 &&
                       run.kernel_w == 2 * run.stride_w;
    if (!depthwise && !dense) {
        return false;
    }
    domain.branch = dense ? Conv3DPolyphaseContract::kBranchDenseNzIngress :
                            Conv3DPolyphaseContract::kBranchS2Preserve;
    domain.batch = static_cast<uint64_t>(run.batch_n);
    domain.groups = static_cast<uint64_t>(run.groups);
    domain.xWidth = static_cast<uint64_t>(run.dedy_w);
    domain.stride = static_cast<uint64_t>(run.stride_w);
    domain.q = static_cast<uint64_t>(run.kernel_w) / domain.stride;
    if (domain.q == 0U || ge::AddOverflow(domain.xWidth, domain.q - 1U, domain.j)) {
        return false;
    }
    domain.alignedCout = dense ? static_cast<uint64_t>(run.dedy_cout) :
                                 Conv3DPolyphaseContract::kBaseN;
    if (ge::MulOverflow(domain.alignedCout, domain.q, domain.kCompact) ||
        ge::MulOverflow(domain.q, static_cast<uint64_t>(Conv3DPolyphaseContract::kBaseN), domain.kStep) ||
        ge::MulOverflow(static_cast<uint64_t>(Conv3DPolyphaseContract::kBaseN), domain.kCompact,
                        domain.phaseB1Bytes) ||
        ge::MulOverflow(domain.phaseB1Bytes, kBf16Bytes, domain.phaseB1Bytes)) {
        return false;
    }
    domain.outputTiles = dense ? static_cast<uint64_t>(run.dedx_cin) : domain.groups;
    domain.nDim = Ops::Base::CeilDiv(domain.outputTiles,
                                     static_cast<uint64_t>(Conv3DPolyphaseContract::kBaseN));
    domain.availableGroups = std::min<uint64_t>(
        std::min<uint64_t>(platform.compileAicNum, platform.aicNum),
        platform.aivNum / Conv3DPolyphaseContract::kAivPerAic);
    return domain.q != 0U && domain.j != 0U && domain.kCompact != 0U && domain.kStep != 0U &&
           domain.nDim != 0U && domain.availableGroups != 0U &&
           domain.alignedCout / Conv3DPolyphaseContract::kBaseN <=
               Conv3DPolyphaseContract::kLoadDataFractalCountMax;
}

bool DeriveAiv0Need(const PolyphaseSearchDomain& domain, const PolyphasePlatformSnapshot& platform,
                    uint64_t outputM, uint64_t& needBytes)
{
    needBytes = 0U;
    const uint64_t vectorBf16 = platform.vectorRegBytes / kBf16Bytes;
    if (outputM == 0U || platform.dataBlockBytes == 0U || vectorBf16 == 0U ||
        platform.vectorRegBytes % kBf16Bytes != 0U) {
        return false;
    }
    uint64_t slot = 0U;
    uint64_t validRow = 0U;
    uint64_t storedRow = 0U;
    uint64_t envelope = 0U;
    if (ge::MulOverflow(static_cast<uint64_t>(Conv3DPolyphaseContract::kBaseN), outputM, slot) ||
        ge::MulOverflow(domain.stride, outputM, validRow)) {
        return false;
    }
    storedRow = domain.stride == 2U ? validRow : Ops::Base::CeilAlign(validRow, vectorBf16);
    if (storedRow == std::numeric_limits<uint64_t>::max() ||
        ge::MulOverflow(domain.stride, static_cast<uint64_t>(Conv3DPolyphaseContract::kBaseN), envelope) ||
        ge::MulOverflow(envelope, outputM, envelope)) {
        return false;
    }
    const uint64_t gatherRow = Ops::Base::CeilAlign(validRow, vectorBf16);
    if (gatherRow == std::numeric_limits<uint64_t>::max() ||
        gatherRow > std::numeric_limits<uint16_t>::max() ||
        envelope > std::numeric_limits<uint16_t>::max()) {
        return false;
    }

    uint64_t phase = 0U;
    uint64_t transformed = 0U;
    uint64_t elements = 0U;
    uint64_t bank = 0U;
    if (ge::MulOverflow(domain.stride, slot, phase) ||
        ge::MulOverflow(static_cast<uint64_t>(Conv3DPolyphaseContract::kBaseN), storedRow, transformed)) {
        return false;
    }
    if (domain.branch == Conv3DPolyphaseContract::kBranchDenseNzIngress) {
        uint64_t sourceBytes = 0U;
        uint64_t phaseBytes = 0U;
        uint64_t outputBytes = 0U;
        uint64_t biasBytes = 0U;
        uint64_t indexBytes = 0U;
        if (ge::MulOverflow(phase, kL0cBytes, sourceBytes) ||
            ge::MulOverflow(phase, kBf16Bytes, phaseBytes) ||
            ge::MulOverflow(transformed, kBf16Bytes, outputBytes) ||
            ge::MulOverflow(static_cast<uint64_t>(Conv3DPolyphaseContract::kBaseN), kL0cBytes, biasBytes) ||
            ge::MulOverflow(domain.stride == 2U ? 0U : storedRow, kBf16Bytes, indexBytes)) {
            return false;
        }
        sourceBytes = Ops::Base::CeilAlign(sourceBytes, platform.dataBlockBytes);
        phaseBytes = Ops::Base::CeilAlign(phaseBytes, platform.dataBlockBytes);
        outputBytes = Ops::Base::CeilAlign(outputBytes, platform.dataBlockBytes);
        biasBytes = Ops::Base::CeilAlign(biasBytes, platform.dataBlockBytes);
        indexBytes = Ops::Base::CeilAlign(indexBytes, platform.dataBlockBytes);
        if (sourceBytes == std::numeric_limits<uint64_t>::max() ||
            phaseBytes == std::numeric_limits<uint64_t>::max() ||
            outputBytes == std::numeric_limits<uint64_t>::max() ||
            biasBytes == std::numeric_limits<uint64_t>::max() ||
            indexBytes == std::numeric_limits<uint64_t>::max() ||
            ge::AddOverflow(sourceBytes, phaseBytes, bank) ||
            ge::AddOverflow(bank, outputBytes, bank) || ge::AddOverflow(bank, biasBytes, bank) ||
            ge::AddOverflow(bank, indexBytes, bank)) {
            return false;
        }
    } else if (ge::AddOverflow(phase, transformed, elements) ||
               ge::AddOverflow(elements, domain.stride == 2U ? 0U : storedRow, elements) ||
               ge::MulOverflow(elements, kBf16Bytes, bank)) {
        return false;
    }
    bank = Ops::Base::CeilAlign(bank, platform.dataBlockBytes);
    if (bank == std::numeric_limits<uint64_t>::max() || ge::MulOverflow(bank, 2U, needBytes)) {
        return false;
    }
    return needBytes != std::numeric_limits<uint64_t>::max() && needBytes <= platform.ubBytes;
}

bool MonotonicStripeFits(const PolyphaseSearchDomain& domain, const PolyphasePlatformSnapshot& platform,
                         uint8_t residencyMode, uint64_t baseM, uint64_t stripe)
{
    if (domain.q == 0U || baseM == 0U || stripe == 0U || platform.dataBlockBytes == 0U ||
        (residencyMode != Conv3DPolyphaseContract::kAllPhaseB1 &&
         residencyMode != Conv3DPolyphaseContract::kOnePhaseB1)) {
        return false;
    }
    const uint64_t b1PhaseBanks = residencyMode == Conv3DPolyphaseContract::kAllPhaseB1 ? domain.stride : 1U;
    uint64_t residentB1 = 0U;
    if (ge::MulOverflow(domain.phaseB1Bytes, Conv3DPolyphaseContract::kB1Pbuffer, residentB1) ||
        ge::MulOverflow(residentB1, b1PhaseBanks, residentB1)) {
        return false;
    }

    uint64_t a1Width = 0U;
    uint64_t a1Bytes = 0U;
    uint64_t l1Need = 0U;
    if (ge::AddOverflow(stripe, domain.q - 1U, a1Width) ||
        a1Width > Conv3DPolyphaseContract::kLoadDataA1WFieldMax ||
        ge::MulOverflow(domain.alignedCout, a1Width, a1Bytes) ||
        ge::MulOverflow(a1Bytes, kBf16Bytes, a1Bytes)) {
        return false;
    }
    a1Bytes = Ops::Base::CeilAlign(a1Bytes, platform.dataBlockBytes);
    if (a1Bytes == std::numeric_limits<uint64_t>::max() || ge::AddOverflow(a1Bytes, residentB1, l1Need)) {
        return false;
    }
    l1Need = Ops::Base::CeilAlign(l1Need, platform.dataBlockBytes);
    if (l1Need == std::numeric_limits<uint64_t>::max() || l1Need > platform.l1Bytes) {
        return false;
    }

    const uint64_t outputM = residencyMode == Conv3DPolyphaseContract::kAllPhaseB1 ? baseM : stripe;
    uint64_t aiv0Need = 0U;
    return DeriveAiv0Need(domain, platform, outputM, aiv0Need);
}

bool CandidateFits(const PolyphaseSearchDomain& domain, const PolyphasePlatformSnapshot& platform,
                   uint8_t residencyMode, uint64_t baseM, uint64_t baseK, uint64_t stripe)
{
    if (!MonotonicStripeFits(domain, platform, residencyMode, baseM, stripe)) {
        return false;
    }

    const uint64_t l0K = domain.branch == Conv3DPolyphaseContract::kBranchDenseNzIngress ?
                             baseK / domain.q : baseK;
    uint64_t l0ABank = 0U;
    uint64_t l0BBank = 0U;
    uint64_t l0CBank = 0U;
    if (l0K == 0U || ge::MulOverflow(baseM, l0K, l0ABank) ||
        ge::MulOverflow(l0ABank, kBf16Bytes, l0ABank) ||
        ge::MulOverflow(static_cast<uint64_t>(Conv3DPolyphaseContract::kBaseN), l0K, l0BBank) ||
        ge::MulOverflow(l0BBank, kBf16Bytes, l0BBank) ||
        ge::MulOverflow(baseM, static_cast<uint64_t>(Conv3DPolyphaseContract::kBaseN), l0CBank) ||
        ge::MulOverflow(l0CBank, kL0cBytes, l0CBank)) {
        return false;
    }
    l0ABank = Ops::Base::CeilAlign(l0ABank, static_cast<uint64_t>(Conv3DPolyphaseContract::kL0ABankAlignBytes));
    l0BBank = Ops::Base::CeilAlign(l0BBank, static_cast<uint64_t>(Conv3DPolyphaseContract::kL0ABankAlignBytes));
    l0CBank = Ops::Base::CeilAlign(l0CBank, static_cast<uint64_t>(Conv3DPolyphaseContract::kL0CBankAlignBytes));
    uint64_t l0ANeed = 0U;
    uint64_t l0BNeed = 0U;
    if (l0ABank == std::numeric_limits<uint64_t>::max() ||
        l0BBank == std::numeric_limits<uint64_t>::max() ||
        l0CBank == std::numeric_limits<uint64_t>::max() ||
        ge::MulOverflow(l0ABank, Conv3DPolyphaseContract::kL0Pbuffer, l0ANeed) ||
        ge::MulOverflow(l0BBank, Conv3DPolyphaseContract::kL0Pbuffer, l0BNeed) ||
        l0ANeed > platform.l0ABytes || l0BNeed > platform.l0BBytes || l0CBank > platform.l0CBytes) {
        return false;
    }

    return true;
}

uint64_t CeilLog2(uint64_t value)
{
    if (value <= 1U) {
        return 0U;
    }
    uint64_t result = 0U;
    --value;
    while (value != 0U) {
        value >>= 1U;
        ++result;
    }
    return result;
}

bool LastMonotonicFeasibleStripe(const PolyphaseSearchDomain& domain,
                                 const PolyphasePlatformSnapshot& platform,
                                 uint8_t residencyMode, uint64_t baseM,
                                 uint64_t shapeStripeEnd, uint64_t& stripeEnd,
                                 uint64_t& probeCount)
{
    stripeEnd = 0U;
    probeCount = 0U;
    if (baseM == 0U || shapeStripeEnd < baseM) {
        return true;
    }
    const uint64_t lastOrdinal = shapeStripeEnd / baseM;
    ++probeCount;
    if (!MonotonicStripeFits(domain, platform, residencyMode, baseM, baseM)) {
        return true;
    }

    uint64_t low = 1U;
    uint64_t high = lastOrdinal;
    while (low < high) {
        const uint64_t middle = low + (high - low + 1U) / 2U;
        uint64_t stripe = 0U;
        if (ge::MulOverflow(middle, baseM, stripe)) {
            return false;
        }
        ++probeCount;
        if (MonotonicStripeFits(domain, platform, residencyMode, baseM, stripe)) {
            low = middle;
        } else {
            high = middle - 1U;
        }
    }
    return !ge::MulOverflow(low, baseM, stripeEnd);
}

bool AddStat(uint64_t value, uint64_t& total)
{
    uint64_t next = 0U;
    if (ge::AddOverflow(total, value, next)) {
        return false;
    }
    total = next;
    return true;
}

bool SolvePolyphasePlanImpl(const PolyphaseNormalizedInput& input,
                            const PolyphasePlatformSnapshot& platform,
                            bool useMonotonicBound, PolyphasePlan& plan,
                            PolyphaseSearchStats* stats)
{
    plan = {};
    if (stats != nullptr) {
        *stats = {};
    }
    PolyphaseSearchDomain domain{};
    if (!BuildSearchDomain(input, platform, domain)) {
        return false;
    }
    // The legacy protocol materializes the complete compact K in instruction fields.
    // Coarse mode has a separate per-chunk gate and does not enter this planner.
    if (domain.kCompact > Conv3DPolyphaseContract::kMmadKFieldMax ||
        domain.kCompact > std::numeric_limits<uint16_t>::max()) {
        return false;
    }

    uint64_t aiv1Need = 0U;
    if (domain.branch == Conv3DPolyphaseContract::kBranchDenseNzIngress) {
        aiv1Need = domain.phaseB1Bytes;
    } else if (ge::MulOverflow(domain.phaseB1Bytes, 2U, aiv1Need) ||
               ge::AddOverflow(aiv1Need, platform.vectorRegBytes, aiv1Need)) {
        return false;
    }
    if (aiv1Need > platform.ubBytes) {
        return false;
    }

    constexpr std::array<uint64_t, 16> kBaseMCandidates = {
        256U, 240U, 224U, 208U, 192U, 176U, 160U, 144U,
        128U, 112U, 96U, 80U, 64U, 48U, 32U, 16U};
    constexpr std::array<uint8_t, 2> kResidencyModes = {
        Conv3DPolyphaseContract::kAllPhaseB1, Conv3DPolyphaseContract::kOnePhaseB1};

    bool found = false;
    std::array<uint64_t, 12> bestScore{};
    for (const uint8_t mode : kResidencyModes) {
        for (const uint64_t baseM : kBaseMCandidates) {
            const uint64_t shapeEnd = Ops::Base::CeilAlign(domain.j, baseM);
            if (shapeEnd == std::numeric_limits<uint64_t>::max() || domain.q - 1U >
                Conv3DPolyphaseContract::kLoadDataA1WFieldMax) {
                continue;
            }
            const uint64_t fieldEnd = Ops::Base::FloorAlign(
                Conv3DPolyphaseContract::kLoadDataA1WFieldMax - (domain.q - 1U), baseM);
            const uint64_t shapeOrdinals = shapeEnd / baseM;
            const uint64_t fieldOrdinals = fieldEnd / baseM;
            const uint64_t candidateLimit = std::min(shapeOrdinals, fieldOrdinals);
            if (candidateLimit > Conv3DPolyphaseContract::kMaxStripeCandidates) {
                return false;
            }
            for (uint64_t baseK = domain.kStep; baseK <= domain.kCompact;) {
                uint64_t stripeEnd = std::min(shapeEnd, fieldEnd);
                uint64_t probes = 0U;
                const uint64_t probeLimit = CeilLog2(shapeOrdinals) + 1U;
                if (useMonotonicBound &&
                    !LastMonotonicFeasibleStripe(
                        domain, platform, mode, baseM, shapeEnd, stripeEnd, probes)) {
                    return false;
                }
                if (probes > probeLimit) {
                    return false;
                }
                if (stats != nullptr) {
                    if (!AddStat(1U, stats->candidateGroups) ||
                        !AddStat(probes, stats->monotonicProbes) ||
                        !AddStat(probeLimit, stats->monotonicProbeLimit) ||
                        !AddStat(candidateLimit, stats->linearCandidateLimit)) {
                        return false;
                    }
                }
                for (uint64_t stripe = baseM; stripe <= stripeEnd; stripe += baseM) {
                    if (stats != nullptr) {
                        const size_t residencyIndex =
                            mode == Conv3DPolyphaseContract::kAllPhaseB1 ? 0U : 1U;
                        if (!AddStat(1U, stats->linearCandidates) ||
                            !AddStat(1U, stats->residencyCandidates[residencyIndex])) {
                            return false;
                        }
                    }
                    if (!CandidateFits(domain, platform, mode, baseM, baseK, stripe)) {
                        continue;
                    }
                    const uint64_t mDim = Ops::Base::CeilDiv(domain.j, stripe);
                    uint64_t workItems = 0U;
                    if (ge::MulOverflow(domain.batch, domain.nDim, workItems) ||
                        ge::MulOverflow(workItems, mDim, workItems) || workItems == 0U ||
                        workItems > std::numeric_limits<uint32_t>::max()) {
                        continue;
                    }
                    const uint64_t usedGroups = std::min(workItems, domain.availableGroups);
                    const uint64_t waves = Ops::Base::CeilDiv(workItems, domain.availableGroups);
                    uint64_t waveSlots = 0U;
                    if (usedGroups == 0U || ge::MulOverflow(waves, domain.availableGroups, waveSlots) ||
                        waveSlots < workItems) {
                        continue;
                    }

                    uint64_t filterBytes = 0U;
                    uint64_t aBytes = 0U;
                    uint64_t overlapBytes = 0U;
                    uint64_t innerTiles = 0U;
                    uint64_t innerOps = 0U;
                    uint64_t trafficOps = 0U;
                    if (ge::MulOverflow(workItems, domain.stride, filterBytes) ||
                        ge::MulOverflow(filterBytes, Conv3DPolyphaseContract::kBaseN, filterBytes) ||
                        ge::MulOverflow(filterBytes, domain.q, filterBytes) ||
                        ge::MulOverflow(filterBytes, kBf16Bytes, filterBytes) ||
                        ge::MulOverflow(workItems, domain.alignedCout, aBytes) ||
                        ge::MulOverflow(aBytes, stripe + domain.q - 1U, aBytes) ||
                        ge::MulOverflow(aBytes, kBf16Bytes, aBytes) ||
                        ge::MulOverflow(workItems, domain.alignedCout, overlapBytes) ||
                        ge::MulOverflow(overlapBytes, domain.q - 1U, overlapBytes) ||
                        ge::MulOverflow(overlapBytes, kBf16Bytes, overlapBytes) ||
                        ge::MulOverflow(workItems, Ops::Base::CeilDiv(stripe, baseM), innerTiles) ||
                        ge::MulOverflow(innerTiles, domain.stride, innerOps) ||
                        ge::MulOverflow(innerOps, Ops::Base::CeilDiv(domain.kCompact, baseK), innerOps) ||
                        ge::MulOverflow(innerTiles, domain.stride, trafficOps)) {
                        continue;
                    }
                    const uint64_t nTail = domain.nDim * Conv3DPolyphaseContract::kBaseN -
                                           domain.outputTiles;
                    const uint64_t jTail = mDim * stripe - domain.j;
                    const uint64_t modePenalty = mode == Conv3DPolyphaseContract::kOnePhaseB1 ? 1U : 0U;
                    const std::array<uint64_t, 12> score = {
                        waves, waveSlots - workItems, innerOps, trafficOps,
                        filterBytes, aBytes, overlapBytes, nTail, jTail, modePenalty,
                        std::numeric_limits<uint64_t>::max() - baseK,
                        std::numeric_limits<uint64_t>::max() - baseM};
                    if (!found || score < bestScore) {
                        found = true;
                        bestScore = score;
                        plan.baseM = static_cast<uint32_t>(baseM);
                        plan.baseK = static_cast<uint32_t>(baseK);
                        plan.singleCoreM = static_cast<uint32_t>(stripe);
                        plan.nDim = static_cast<uint32_t>(domain.nDim);
                        plan.mDim = static_cast<uint32_t>(mDim);
                        plan.coreNum = static_cast<uint32_t>(usedGroups);
                        plan.residencyMode = mode;
                        plan.branch = domain.branch;
                        plan.layoutVersion = domain.branch == Conv3DPolyphaseContract::kBranchDenseNzIngress ?
                            Conv3DPolyphaseContract::kBankLocalEpilogueLayoutVersion :
                            Conv3DPolyphaseContract::kNoBiasLayoutVersion;
                    }
                }
                if (baseK > domain.kCompact - domain.kStep) {
                    break;
                }
                baseK += domain.kStep;
            }
        }
    }
    if (stats != nullptr &&
        (stats->monotonicProbes > stats->monotonicProbeLimit ||
         stats->linearCandidates > stats->linearCandidateLimit)) {
        return false;
    }
    if (!found) {
        return false;
    }
    Conv3DPolyphaseContract::PolyphaseCapacitySnapshot capacity{
        platform.l1Bytes, platform.l0ABytes, platform.l0BBytes, platform.l0CBytes,
        platform.ubBytes, platform.dataBlockBytes, platform.vectorRegBytes};
    const Conv3DPolyphaseContract::PolyphaseLayoutInput layoutInput{
        plan.branch, static_cast<uint32_t>(domain.stride), static_cast<uint32_t>(domain.q),
        domain.alignedCout, plan.baseM, plan.baseK, plan.singleCoreM, plan.residencyMode};
    if (!Conv3DPolyphaseContract::TryDeriveMemoryLayout(layoutInput, capacity, plan.memoryLayout)) {
        return false;
    }
    uint64_t segmentCount = 0U;
    uint64_t segmentTail = 0U;
    if (ge::AddOverflow(domain.kCompact / plan.baseK,
                        static_cast<uint64_t>(domain.kCompact % plan.baseK != 0U), segmentCount) ||
        !Conv3DPolyphaseContract::TryKSegmentTail(domain.kCompact, plan.baseK, segmentCount, segmentTail) ||
        domain.kCompact > std::numeric_limits<uint32_t>::max() ||
        segmentCount > std::numeric_limits<uint32_t>::max() ||
        segmentTail > std::numeric_limits<uint32_t>::max() ||
        plan.memoryLayout.channelTile > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    plan.fullK = static_cast<uint32_t>(domain.kCompact);
    plan.kSegment = static_cast<uint32_t>(segmentCount);
    plan.kSegmentTail = static_cast<uint32_t>(segmentTail);
    plan.channelTile = static_cast<uint32_t>(plan.memoryLayout.channelTile);
    plan.usage = {plan.memoryLayout.l1NeedBytes, plan.memoryLayout.l0ANeedBytes,
                  plan.memoryLayout.l0BNeedBytes, plan.memoryLayout.l0CNeedBytes,
                  std::max(plan.memoryLayout.aiv0NeedBytes, plan.memoryLayout.aiv1NeedBytes)};
    return true;
}

uint64_t GreatestWorkDivisor(uint64_t workItems, uint64_t availableAic)
{
    uint64_t divisor = std::min(workItems, availableAic);
    while (divisor > 1U && workItems % divisor != 0U) {
        --divisor;
    }
    return divisor;
}

bool HasRepresentableGmAccess(const PolyphaseNormalizedInput& input, const PolyphasePlan* plan);

bool TryBuildCoarseFilterPlan(const PolyphaseNormalizedInput& input,
                              const PolyphasePlatformSnapshot& platform,
                              PolyphasePlan& plan)
{
    plan = {};
    // Frozen 1D dense sweep: the coarse plan wins in aggregate through
    // dedy_w=1520; wider inputs retain the generic polyphase plan.
    constexpr uint32_t kCoarseMaxDedyWidth = 1520U;
    PolyphaseSearchDomain domain{};
    if (input.runInfo.dedy_w > kCoarseMaxDedyWidth ||
        !BuildSearchDomain(input, platform, domain) ||
        domain.branch != Conv3DPolyphaseContract::kBranchDenseNzIngress ||
        input.runInfo.dedy_cout % Conv3DPolyphaseContract::kBaseN != 0 ||
        domain.batch > std::numeric_limits<uint32_t>::max() ||
        Ops::Base::CeilDiv(static_cast<uint64_t>(input.runInfo.dedx_cin),
                           static_cast<uint64_t>(Conv3DPolyphaseContract::kCoarseOutputChannelTile)) >
            std::numeric_limits<uint32_t>::max()) {
        return false;
    }

    const uint64_t coarseNDim = Ops::Base::CeilDiv(
        static_cast<uint64_t>(input.runInfo.dedx_cin),
        static_cast<uint64_t>(Conv3DPolyphaseContract::kCoarseOutputChannelTile));
    const uint64_t fullM = Ops::Base::CeilAlign(
        domain.j, static_cast<uint64_t>(Conv3DPolyphaseContract::kBaseN));
    if (fullM == std::numeric_limits<uint64_t>::max() || fullM == 0U) {
        return false;
    }

    const Conv3DPolyphaseContract::PolyphaseCapacitySnapshot capacity{
        platform.l1Bytes, platform.l0ABytes, platform.l0BBytes, platform.l0CBytes,
        platform.ubBytes, platform.dataBlockBytes, platform.vectorRegBytes};
    // Retain the measured S4 tile choices.  Other dense shapes try the
    // full width first, then bounded width tiles until the capacity gate fits.
    const auto& run = input.runInfo;
    const uint64_t tiledM = run.stride_w == 4 && run.kernel_w == 8 &&
        run.dedy_cout == 768 && run.dedx_cin == 384 &&
        (run.dedy_w == 300 || run.dedy_w == 380 || run.dedy_w == 490) ?
        (run.dedy_w == 300 ? 112U : (run.dedy_w == 380 ? 128U : 176U)) : 0U;
    for (const uint64_t baseM : std::array<uint64_t, 18>{
             fullM, tiledM, 256U, 240U, 224U, 208U, 192U, 176U,
             160U, 144U, 128U, 112U, 96U, 80U, 64U, 48U, 32U, 16U}) {
        if (baseM == 0U || baseM > std::numeric_limits<uint32_t>::max()) {
            continue;
        }
        const uint64_t singleCoreM = baseM;
        const uint64_t mDim = Ops::Base::CeilDiv(domain.j, singleCoreM);
        uint64_t workItems = 0U;
        if (ge::MulOverflow(domain.batch, coarseNDim, workItems) ||
            ge::MulOverflow(workItems, mDim, workItems) || workItems == 0U ||
            workItems > std::numeric_limits<uint32_t>::max()) {
            continue;
        }
        const uint64_t coreNum = std::min(workItems, domain.availableGroups);
        uint64_t a1Width = 0U;
        if (mDim > std::numeric_limits<uint32_t>::max() ||
            coreNum == 0U || coreNum > std::numeric_limits<uint32_t>::max() ||
            ge::AddOverflow(baseM, domain.q - 1U, a1Width) ||
            a1Width > Conv3DPolyphaseContract::kLoadDataA1WFieldMax) {
            continue;
        }
        for (uint64_t channelTile = std::min<uint64_t>(
                 Conv3DPolyphaseContract::kCoarseChannelTileMax, domain.alignedCout);
             channelTile >= kCoarseChannelTileStep;
             channelTile -= kCoarseChannelTileStep) {
        uint64_t baseK = 0U;
        if (ge::MulOverflow(channelTile, domain.q, baseK) || baseK == 0U ||
            baseK > Conv3DPolyphaseContract::kCoarseBaseKMax ||
            baseK > std::numeric_limits<uint32_t>::max()) {
            continue;
        }
        const Conv3DPolyphaseContract::CoarseFilterLayoutInput layoutInput{
            domain.branch, static_cast<uint32_t>(domain.stride), static_cast<uint32_t>(domain.q),
            static_cast<uint64_t>(input.runInfo.kernel_w), domain.alignedCout,
            static_cast<uint64_t>(input.runInfo.dedx_cin), baseM, baseK, singleCoreM,
            static_cast<uint32_t>(mDim),
            Conv3DPolyphaseContract::kOnePhaseB1};
        Conv3DPolyphaseContract::PolyphaseMemoryLayout layout{};
        if (!Conv3DPolyphaseContract::TryDeriveCoarseFilterLayout(layoutInput, capacity, layout) ||
            layout.channelTile != channelTile || layout.a1Width != a1Width ||
            layout.aiv1NeedBytes != 0U) {
            continue;
        }

        uint64_t kSegment = 0U;
        uint64_t kSegmentTail = 0U;
        if (ge::AddOverflow(domain.kCompact / baseK,
                            static_cast<uint64_t>(domain.kCompact % baseK != 0U), kSegment) ||
            !Conv3DPolyphaseContract::TryKSegmentTail(
                domain.kCompact, baseK, kSegment, kSegmentTail) ||
            domain.kCompact > std::numeric_limits<uint32_t>::max() ||
            kSegment > std::numeric_limits<uint32_t>::max() ||
            kSegmentTail > std::numeric_limits<uint32_t>::max()) {
            continue;
        }

        PolyphasePlan candidate{};
        candidate.baseM = static_cast<uint32_t>(baseM);
        candidate.baseK = static_cast<uint32_t>(baseK);
        candidate.singleCoreM = static_cast<uint32_t>(singleCoreM);
        candidate.nDim = static_cast<uint32_t>(coarseNDim);
        candidate.mDim = static_cast<uint32_t>(mDim);
        candidate.coreNum = static_cast<uint32_t>(coreNum);
        candidate.residencyMode = Conv3DPolyphaseContract::kOnePhaseB1;
        candidate.branch = domain.branch;
        candidate.layoutVersion = Conv3DPolyphaseContract::kBankLocalEpilogueLayoutVersion;
        candidate.fullK = static_cast<uint32_t>(domain.kCompact);
        candidate.kSegment = static_cast<uint32_t>(kSegment);
        candidate.kSegmentTail = static_cast<uint32_t>(kSegmentTail);
        candidate.channelTile = static_cast<uint32_t>(channelTile);
        candidate.coarseFilterMode = true;
        candidate.memoryLayout = layout;
        candidate.usage = {layout.l1NeedBytes, layout.l0ANeedBytes,
                           layout.l0BNeedBytes, layout.l0CNeedBytes,
                           std::max(layout.aiv0NeedBytes, layout.aiv1NeedBytes)};
        if (!HasRepresentableGmAccess(input, &candidate)) {
            continue;
        }
        plan = candidate;
        return true;
        }
    }
    return false;
}

bool HasRepresentableGmAccess(const PolyphaseNormalizedInput& input, const PolyphasePlan* plan)
{
    const auto& run = input.runInfo;
    if (run.batch_n <= 0 || run.dedy_cout <= 0 || run.dedx_cin <= 0 || run.groups <= 0 ||
        run.dedy_w <= 0 || run.dedx_w <= 0 || run.kernel_w <= 0 ||
        run.batch_n > static_cast<int64_t>(Conv3DPolyphaseContract::kUint32Max) ||
        run.dedy_cout > static_cast<int64_t>(Conv3DPolyphaseContract::kUint32Max) ||
        run.dedx_cin > static_cast<int64_t>(Conv3DPolyphaseContract::kUint32Max) ||
        run.groups > static_cast<int64_t>(Conv3DPolyphaseContract::kUint32Max) ||
        run.dedy_cout % run.groups != 0 || run.dedx_cin % run.groups != 0 ||
        run.dedy_w > static_cast<int64_t>(Conv3DPolyphaseContract::kUint32Max) ||
        run.dedx_w > static_cast<int64_t>(Conv3DPolyphaseContract::kUint32Max) ||
        run.kernel_w > static_cast<int64_t>(Conv3DPolyphaseContract::kUint32Max) ||
        run.stride_w <= 0 || run.stride_w > static_cast<int64_t>(Conv3DPolyphaseContract::kUint32Max) ||
        run.kernel_w % run.stride_w != 0 ||
        run.kernel_w - 1 > std::numeric_limits<int32_t>::max()) {
        return false;
    }

    const uint64_t batch = static_cast<uint64_t>(run.batch_n);
    const uint64_t xChannels = static_cast<uint64_t>(run.dedy_cout);
    const uint64_t yChannels = static_cast<uint64_t>(run.dedx_cin);
    const uint64_t groups = static_cast<uint64_t>(run.groups);
    const uint64_t xWidth = static_cast<uint64_t>(run.dedy_w);
    const uint64_t yWidth = static_cast<uint64_t>(run.dedx_w);
    const uint64_t kernelWidth = static_cast<uint64_t>(run.kernel_w);
    Conv3DPolyphaseContract::PolyphaseGmAccessProof gmAccess;
    if (!Conv3DPolyphaseContract::TryProvePolyphaseGmAccess(
            batch, xChannels, yChannels, groups, xWidth, yWidth, kernelWidth,
            kBf16Bytes, kBf16Bytes, kBf16Bytes, input.hasBias, sizeof(float), gmAccess)) {
        return false;
    }

    const uint64_t q = kernelWidth / static_cast<uint64_t>(run.stride_w);
    if (plan == nullptr) {
        return true;
    }
    uint64_t workItems = 0U;
    uint64_t rounds = 0U;
    Conv3DPolyphaseContract::WorkCoord lastCoord;
    uint64_t nStart = 0U;
    uint64_t uStart = 0U;
    uint64_t phaseStart = 0U;
    uint64_t lastInnerStart = 0U;
    uint64_t signedWindowWidth = 0U;
    int64_t signedWindowStart = 0;
    int64_t signedWindowEnd = 0;
    return plan->baseM != 0U && plan->baseK != 0U && plan->singleCoreM != 0U &&
           plan->baseM <= plan->singleCoreM && plan->singleCoreM % plan->baseM == 0U &&
           plan->nDim != 0U && plan->mDim != 0U && plan->coreNum != 0U &&
           Conv3DPolyphaseContract::TryGetWorkItems(batch, plan->nDim, plan->mDim, workItems) &&
           plan->coreNum <= workItems &&
           Conv3DPolyphaseContract::TryGetRounds(workItems, plan->coreNum, plan->coreNum - 1U, rounds) &&
           rounds != 0U &&
           Conv3DPolyphaseContract::TryDecodeWork(
               workItems - 1U, batch, plan->nDim, plan->mDim, lastCoord) &&
           !ge::MulOverflow(lastCoord.n, Conv3DPolyphaseContract::kBaseN, nStart) &&
           nStart < yChannels &&
           !ge::MulOverflow(lastCoord.m, plan->singleCoreM, uStart) &&
           !ge::AddOverflow(
               uStart, plan->singleCoreM - plan->baseM, lastInnerStart) &&
           !ge::AddOverflow(plan->baseM, q - 1U, signedWindowWidth) &&
           Conv3DPolyphaseContract::TrySignedWindow(
               lastInnerStart, q - 1U, signedWindowWidth, signedWindowStart, signedWindowEnd) &&
           !ge::MulOverflow(uStart, static_cast<uint64_t>(run.stride_w), phaseStart) &&
           !ge::AddOverflow(
               phaseStart, static_cast<uint64_t>(run.stride_w) - 1U, phaseStart) &&
           phaseStart < yWidth;
}

bool HasPolyphaseContract(const PolyphaseNormalizedInput& input, const PolyphasePlatformSnapshot& platform)
{
    const auto& run = input.runInfo;
    if (input.xDtype != ge::DT_BF16 || input.filterDtype != ge::DT_BF16 ||
        input.yDtype != ge::DT_BF16 ||
        input.xStorageFormat != ge::FORMAT_NCDHW || input.filterStorageFormat != ge::FORMAT_NCDHW ||
        input.yStorageFormat != ge::FORMAT_NCDHW || run.batch_n <= 0 || run.groups <= 0 ||
        run.dedy_cout <= 0 || run.dedx_cin <= 0 || run.dedy_cout % run.groups != 0 ||
        run.dedx_cin % run.groups != 0 || run.dedy_d != 1 || run.dedy_h != 1 ||
        run.dedx_d != 1 || run.dedx_h != 1 || run.kernel_d != 1 || run.kernel_h != 1 ||
        run.stride_d != 1 || run.stride_h != 1 || !Conv3DPolyphaseContract::IsSupportedStride(run.stride_w) ||
        run.dilation_d != 1 || run.dilation_h != 1 || run.dilation_w != 1 || run.pad_h != 0 ||
        run.pad_t != 0 || run.pad_u != 0 || run.pad_d != 0 || run.pad_l != 0 || run.pad_r != 0 ||
        run.kernel_w <= 1 || run.kernel_w % run.stride_w != 0 || input.hasOffsetW || input.offsetX != 0 ||
        input.enableHf32 || run.hf32_flag != 0 || run.enRelu0 != 0U || run.enRelu1 != 0U ||
        run.quantMode0 != static_cast<uint8_t>(Ops::NN::Conv::QuantMode::NO_QUANT) ||
        run.quantMode1 != static_cast<uint8_t>(Ops::NN::Conv::QuantMode::NO_QUANT) || run.fixedShiftVal != 0U ||
        platform.npuArch != NpuArch::DAV_3510 || platform.compileAicNum == 0U || platform.aicNum == 0U ||
        platform.aivNum / Conv3DPolyphaseContract::kAivPerAic == 0U || platform.l1Bytes == 0U ||
        platform.l0ABytes == 0U || platform.l0BBytes == 0U || platform.l0CBytes == 0U ||
        platform.ubBytes == 0U || platform.dataBlockBytes == 0U || platform.vectorRegBytes == 0U) {
        return false;
    }
    for (const int64_t value : input.outputPadding) {
        if (value != 0) {
            return false;
        }
    }
    const int64_t yChannelsPerGroup = run.dedx_cin / run.groups;
    if (!Matches(input.xStorageShape, {run.batch_n, run.dedy_cout, 1, 1, run.dedy_w}) ||
        !Matches(input.filterStorageShape, {run.dedy_cout, yChannelsPerGroup, 1, 1, run.kernel_w}) ||
        !Matches(input.yStorageShape, {run.batch_n, run.dedx_cin, 1, 1, run.dedx_w}) ||
        !MatchesOriginX(input.xOriginShape, input.xOriginFormat, run.batch_n, run.dedy_cout, run.dedy_w) ||
        !MatchesOriginFilter(input.filterOriginShape, input.filterOriginFormat, run.dedy_cout,
                             yChannelsPerGroup, run.kernel_w) ||
        !MatchesOriginX(input.yOriginShape, input.yOriginFormat, run.batch_n, run.dedx_cin, run.dedx_w) ||
        input.xOriginFormat != input.yOriginFormat) {
        return false;
    }
    const bool depthwiseNoBias = !input.hasBias && run.groups == run.dedy_cout &&
                                 run.groups == run.dedx_cin && run.stride_w == 2 && run.kernel_w == 12;
    const bool denseBias = input.hasBias && run.groups == 1 &&
                           run.dedy_cout % Conv3DPolyphaseContract::kBaseN == 0 &&
                           run.dedy_cout == 2 * run.dedx_cin &&
                           run.stride_w >= 2 && run.stride_w <= 5 &&
                           run.kernel_w == 2 * run.stride_w;
    if (!depthwiseNoBias && !denseBias) {
        return false;
    }
    if (denseBias &&
        (input.biasDtype != ge::DT_FLOAT || input.biasStorageFormat != ge::FORMAT_ND ||
         input.biasOriginFormat != ge::FORMAT_ND || input.biasStorageShape.rank != 1U ||
         input.biasOriginShape.rank != 1U || input.biasStorageShape.dims[0] != run.dedx_cin ||
         input.biasOriginShape.dims[0] != run.dedx_cin ||
         input.xOriginFormat != ge::FORMAT_NCDHW ||
         input.filterOriginFormat != ge::FORMAT_NCDHW ||
         input.yOriginFormat != ge::FORMAT_NCDHW)) {
        return false;
    }
    uint64_t j = 0U;
    uint64_t expectedWidth = 0U;
    const uint64_t q = static_cast<uint64_t>(run.kernel_w / run.stride_w);
    return !ge::AddOverflow(static_cast<uint64_t>(run.dedy_w), q - 1U, j) &&
           !ge::MulOverflow(j, static_cast<uint64_t>(run.stride_w), expectedWidth) &&
           expectedWidth == static_cast<uint64_t>(run.dedx_w) && HasRepresentableGmAccess(input, nullptr);
}

bool Serialize(const PolyphaseNormalizedInput& input, const PolyphasePlan& plan,
               optiling::Conv3DBackpropInputArch35TilingData& data)
{
    const auto& run = input.runInfo;
    const uint32_t planBaseN = plan.coarseFilterMode ?
        Conv3DPolyphaseContract::kCoarseOutputChannelTile :
        Conv3DPolyphaseContract::kBaseN;
    if (plan.baseM == 0U || plan.baseK == 0U ||
        plan.singleCoreM == 0U || plan.nDim == 0U ||
        plan.mDim == 0U || plan.coreNum == 0U || run.groups <= 0 || run.stride_w <= 0 ||
        run.kernel_w <= 0 || run.kernel_w % run.stride_w != 0 ||
        (plan.residencyMode != Conv3DPolyphaseContract::kAllPhaseB1 &&
         plan.residencyMode != Conv3DPolyphaseContract::kOnePhaseB1) ||
        !Conv3DPolyphaseContract::IsSupportedBranch(plan.branch) ||
        plan.baseM % Conv3DPolyphaseContract::kBaseN != 0U ||
        plan.singleCoreM % plan.baseM != 0U || !HasRepresentableGmAccess(input, &plan)) {
        return false;
    }
    const bool dense = plan.branch == Conv3DPolyphaseContract::kBranchDenseNzIngress;
    if ((dense && (!input.hasBias || run.groups != 1 ||
                   plan.layoutVersion != Conv3DPolyphaseContract::kBankLocalEpilogueLayoutVersion)) ||
        (!dense && (input.hasBias || run.groups != run.dedy_cout || run.groups != run.dedx_cin ||
                    plan.layoutVersion != Conv3DPolyphaseContract::kNoBiasLayoutVersion))) {
        return false;
    }
    const uint32_t q = static_cast<uint32_t>(run.kernel_w / run.stride_w);
    const uint32_t cinG = static_cast<uint32_t>(run.dedx_cin / run.groups);
    const uint32_t coutG = static_cast<uint32_t>(run.dedy_cout / run.groups);
    const uint64_t alignedCout = dense ? static_cast<uint64_t>(run.dedy_cout) :
                                        Conv3DPolyphaseContract::kBaseN;
    uint64_t kCompact = 0U;
    uint64_t kSegment = 0U;
    uint64_t kSegmentTail = 0U;
    uint64_t qC0 = 0U;
    uint64_t j = 0U;
    uint64_t nDimNumerator = 0U;
    uint64_t mDimNumerator = 0U;
    uint64_t workItems = 0U;
    const uint64_t outputTiles = dense ? static_cast<uint64_t>(run.dedx_cin) :
                                        static_cast<uint64_t>(run.groups);
    if (q == 0U || alignedCout > Conv3DPolyphaseContract::kUint32Max ||
        ge::MulOverflow(alignedCout, q, kCompact) ||
        kCompact == 0U || kCompact > Conv3DPolyphaseContract::kUint32Max ||
        ge::MulOverflow(q, Conv3DPolyphaseContract::kBaseN, qC0) ||
        qC0 == 0U || plan.baseK % qC0 != 0U ||
        ge::AddOverflow(
            kCompact / plan.baseK, static_cast<uint64_t>(kCompact % plan.baseK != 0U), kSegment) ||
        !Conv3DPolyphaseContract::TryKSegmentTail(kCompact, plan.baseK, kSegment, kSegmentTail) ||
        ge::AddOverflow(static_cast<uint64_t>(run.dedy_w), q - 1U, j) ||
        ge::AddOverflow(
            outputTiles, planBaseN - 1U, nDimNumerator) ||
        nDimNumerator / planBaseN != plan.nDim ||
        ge::AddOverflow(j, plan.singleCoreM - 1U, mDimNumerator) ||
        mDimNumerator / plan.singleCoreM != plan.mDim ||
        !Conv3DPolyphaseContract::TryGetWorkItems(
            static_cast<uint64_t>(run.batch_n), plan.nDim, plan.mDim, workItems) ||
        plan.coreNum > workItems || plan.fullK != kCompact || plan.kSegment != kSegment ||
        plan.kSegmentTail != kSegmentTail ||
        plan.channelTile != (dense ? plan.baseK / q : plan.baseK) ||
        (plan.coarseFilterMode && (!dense ||
                                   (plan.mDim != 1U && plan.singleCoreM != plan.baseM) ||
                                   plan.singleCoreM < plan.baseM ||
                                   plan.baseK > Conv3DPolyphaseContract::kCoarseBaseKMax))) {
        return false;
    }

    data.set_batchDim(static_cast<uint32_t>(run.batch_n));
    data.set_groupDim(1U);
    data.set_mDim(plan.mDim);
    data.set_kDim(1U);
    data.set_nDim(plan.nDim);
    data.set_dDim(1U);
    data.set_coreNum(plan.coreNum);
    const uint32_t l0Pbuffer = plan.coarseFilterMode ?
        Conv3DPolyphaseContract::kCoarseL0Pbuffer :
        Conv3DPolyphaseContract::kL0Pbuffer;
    data.set_al0Pbuffer(l0Pbuffer);
    data.set_bl0Pbuffer(l0Pbuffer);
    data.set_cl0Pbuffer(Conv3DPolyphaseContract::kL0CSingleBuffer);
    data.set_al1Pbuffer(Conv3DPolyphaseContract::kL1SingleBuffer);
    data.set_bl1Pbuffer(Conv3DPolyphaseContract::kB1Pbuffer);
    data.set_iterateOrder(kIterateOrder);
    data.set_c0(Conv3DPolyphaseContract::kBaseN);
    data.set_c0BitsA(kC0Bits);
    data.set_c0BitsB(kC0Bits);
    data.set_enlarge(dense ? 1U : Conv3DPolyphaseContract::kBaseN);
    data.set_hf32Flag(0U);
    data.set_initOutputFlag(0U);
    data.set_isBiasFullLoad(dense ? 1U : 0U);
    data.set_enableVecTrans(0U);
    data.set_enableFullLoad(plan.residencyMode);
    data.set_quantMode0(0U);
    data.set_quantMode1(0U);
    data.set_batch(static_cast<uint32_t>(run.batch_n));
    data.set_cin(static_cast<uint32_t>(run.dedx_cin));
    data.set_cout(static_cast<uint32_t>(run.dedy_cout));
    data.set_cinG(cinG);
    data.set_coutG(coutG);
    data.set_cin1(static_cast<uint32_t>(Ops::Base::CeilDiv(
        static_cast<uint64_t>(run.dedx_cin), static_cast<uint64_t>(Conv3DPolyphaseContract::kBaseN))));
    data.set_cout1(static_cast<uint32_t>(Ops::Base::CeilDiv(
        static_cast<uint64_t>(run.dedy_cout), static_cast<uint64_t>(Conv3DPolyphaseContract::kBaseN))));
    data.set_cin1G(static_cast<uint32_t>(Ops::Base::CeilDiv(
        static_cast<uint64_t>(cinG), static_cast<uint64_t>(Conv3DPolyphaseContract::kBaseN))));
    data.set_cout1G(static_cast<uint32_t>(Ops::Base::CeilDiv(
        static_cast<uint64_t>(coutG), static_cast<uint64_t>(Conv3DPolyphaseContract::kBaseN))));
    data.set_dout(1U);
    data.set_ho(1U);
    data.set_wo(static_cast<uint32_t>(run.dedy_w));
    data.set_di(1U);
    data.set_hi(1U);
    data.set_wi(static_cast<uint32_t>(run.dedx_w));
    data.set_dk(1U);
    data.set_hk(1U);
    data.set_wk(static_cast<uint32_t>(run.kernel_w));
    data.set_group(static_cast<uint32_t>(run.groups));
    data.set_oriGroup(static_cast<uint32_t>(run.groups));
    data.set_strideD(1U);
    data.set_strideH(1U);
    data.set_strideW(static_cast<uint32_t>(run.stride_w));
    data.set_padFront(0U);
    data.set_padBack(0U);
    data.set_padUp(0U);
    data.set_padDown(0U);
    data.set_padLeft(0U);
    data.set_padRight(0U);
    data.set_backpropPadTail(0);
    data.set_backpropPadUp(0);
    data.set_backpropPadDown(0);
    data.set_backpropPadLeft(run.kernel_w - 1);
    data.set_backpropPadRight(run.kernel_w - 1);
    data.set_dilationD(1U);
    data.set_dilationH(1U);
    data.set_dilationW(1U);
    data.set_singleCoreGroup(dense ? 1U : Conv3DPolyphaseContract::kBaseN);
    data.set_singleCoreCout(static_cast<uint32_t>(alignedCout));
    data.set_singleCoreCin(planBaseN);
    data.set_singleCoreDin(1U);
    data.set_baseM(plan.baseM);
    data.set_baseK(plan.baseK);
    data.set_baseN(planBaseN);
    data.set_stepKa(q);
    data.set_stepKb(static_cast<uint32_t>(run.stride_w));
    data.set_singleIterateDk(1U);
    data.set_singleCoreBatch(1U);
    data.set_singleCoreM(plan.singleCoreM);
    data.set_enRelu0(0U);
    data.set_enRelu1(0U);
    data.set_kSegment(kSegment);
    data.set_kSegmentTail(kSegmentTail);
    data.set_kValueSegment(kCompact);
    data.set_enableSplitK(false);
    data.set_useUbAccumForSplitK(false);
    data.set_offsetX(0);
    data.set_kSCoutFullLoad(0U);
    data.set_kSUseWorkSpace(0U);
    data.set_khDilation(1U);
    data.set_kwDilation(q);
    data.set_hoExpand(1U);
    data.set_woExpand(static_cast<uint32_t>(run.dedy_w));
    data.set_dkHkWk(q);
    data.set_hkWk(q);
    data.set_fixedShiftVal(0U);
    data.set_dualOutput(0U);

    uint8_t reserved[Conv3DPolyphaseContract::kReservedCount] = {};
    reserved[Conv3DPolyphaseContract::kReservedAbiIndex] =
        plan.coarseFilterMode ? Conv3DPolyphaseContract::kCoarseFilterAbiVersion :
                                Conv3DPolyphaseContract::kAbiVersion;
    reserved[Conv3DPolyphaseContract::kReservedBranchIndex] =
        plan.branch;
    reserved[Conv3DPolyphaseContract::kReservedResidencyIndex] = plan.residencyMode;
    reserved[Conv3DPolyphaseContract::kReservedFlagsIndex] =
        Conv3DPolyphaseContract::PackFlags(dense, plan.layoutVersion,
                                          plan.coarseFilterMode);
    data.set_reserved(reserved);
    return true;
}

} // namespace

namespace Ops {
namespace NN {
namespace Conv {

bool TryBuildPolyphasePlan(const PolyphaseNormalizedInput& input,
                           const PolyphasePlatformSnapshot& platform,
                           PolyphasePlan& plan,
                           PolyphaseSearchStats* stats)
{
    PolyphasePlan coarsePlan{};
    if (TryBuildCoarseFilterPlan(input, platform, coarsePlan)) {
        plan = coarsePlan;
        if (stats != nullptr) {
            *stats = {};
        }
        return true;
    }
    return SolvePolyphasePlanImpl(input, platform, true, plan, stats);
}

bool TryBuildPolyphasePlanExhaustive(const PolyphaseNormalizedInput& input,
                                     const PolyphasePlatformSnapshot& platform,
                                     PolyphasePlan& plan,
                                     PolyphaseSearchStats* stats)
{
    PolyphasePlan coarsePlan{};
    if (TryBuildCoarseFilterPlan(input, platform, coarsePlan)) {
        plan = coarsePlan;
        if (stats != nullptr) {
            *stats = {};
        }
        return true;
    }
    return SolvePolyphasePlanImpl(input, platform, false, plan, stats);
}

bool TryBuildPolyphasePlan(const PolyphaseNormalizedInput& input,
                           const PolyphasePlatformSnapshot& platform,
                           PolyphaseKind kind, PolyphasePlan& plan)
{
    return TryBuildPolyphasePlan(input, platform, plan) &&
           plan.branch == static_cast<uint8_t>(kind);
}

bool IsPolyphaseInputSupported(const PolyphaseNormalizedInput& input,
                               const PolyphasePlatformSnapshot& platform,
                               PolyphaseKind kind)
{
    PolyphasePlan plan{};
    return HasPolyphaseContract(input, platform) &&
           TryBuildPolyphasePlan(input, platform, kind, plan);
}

bool SerializePolyphaseTilingData(const PolyphaseNormalizedInput& input, PolyphaseKind kind,
                                  const PolyphasePlan& plan,
                                  optiling::Conv3DBackpropInputArch35TilingData& data)
{
    return plan.branch == static_cast<uint8_t>(kind) && Serialize(input, plan, data);
}

bool GetPolyphaseCapacityUsage(const PolyphaseNormalizedInput& input,
                               const PolyphasePlatformSnapshot& platform,
                               PolyphaseKind kind, uint32_t baseM, uint32_t channelTile,
                               uint32_t singleCoreM, uint8_t residencyMode,
                               PolyphaseCapacityUsage& usage)
{
    usage = {};
    const auto& run = input.runInfo;
    if (run.stride_w <= 0 || run.kernel_w <= 0 || run.kernel_w % run.stride_w != 0) {
        return false;
    }
    const bool dense = kind == PolyphaseKind::DENSE_BIAS;
    const uint64_t baseK = dense ? static_cast<uint64_t>(channelTile) *
                                      static_cast<uint64_t>(run.kernel_w / run.stride_w) :
                                  channelTile;
    if (baseK > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    Conv3DPolyphaseContract::PolyphaseCapacitySnapshot capacity{
        platform.l1Bytes, platform.l0ABytes, platform.l0BBytes, platform.l0CBytes,
        platform.ubBytes, platform.dataBlockBytes, platform.vectorRegBytes};
    Conv3DPolyphaseContract::PolyphaseLayoutInput layoutInput{
        static_cast<uint32_t>(kind), static_cast<uint32_t>(run.stride_w),
        static_cast<uint32_t>(run.kernel_w / run.stride_w),
        dense ? static_cast<uint64_t>(run.dedy_cout) : Conv3DPolyphaseContract::kBaseN,
        baseM, baseK, singleCoreM, residencyMode};
    Conv3DPolyphaseContract::PolyphaseMemoryLayout layout{};
    if (!Conv3DPolyphaseContract::TryDeriveMemoryLayout(layoutInput, capacity, layout)) {
        return false;
    }
    usage = {layout.l1NeedBytes, layout.l0ANeedBytes, layout.l0BNeedBytes,
             layout.l0CNeedBytes, std::max(layout.aiv0NeedBytes, layout.aiv1NeedBytes)};
    return true;
}

Conv3DBackpropInputV2PolyphaseTiling::Conv3DBackpropInputV2PolyphaseTiling(
    gert::TilingContext* context, optiling::OpTypeV2 opType, uint8_t requiredBranch)
    : Ops::NN::Optiling::TilingBaseClass(context), opType_(opType), requiredBranch_(requiredBranch)
{
    ResetState();
}

void Conv3DBackpropInputV2PolyphaseTiling::Reset(gert::TilingContext* context)
{
    Ops::NN::Optiling::TilingBaseClass::Reset(context);
    ResetState();
}

void Conv3DBackpropInputV2PolyphaseTiling::ResetState()
{
    normalizedInput_ = {};
    platformSnapshot_ = {};
    cachedPlan_ = {};
    planValid_ = false;
}

ge::graphStatus Conv3DBackpropInputV2PolyphaseTiling::GetShapeAttrsInfo()
{
    if (context_ == nullptr || context_->GetAttrs() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto* xShape = context_->GetInputShape(kTransposeXIndex);
    auto* filterShape = context_->GetInputShape(kTransposeFilterIndex);
    auto* yShape = context_->GetOutputShape(kYIndex);
    auto* xDesc = context_->GetInputDesc(kTransposeXIndex);
    auto* filterDesc = context_->GetInputDesc(kTransposeFilterIndex);
    auto* yDesc = context_->GetOutputDesc(kYIndex);
    if (xShape == nullptr || filterShape == nullptr || yShape == nullptr ||
        xDesc == nullptr || filterDesc == nullptr || yDesc == nullptr ||
        !SetRunInfoToV2(context_, normalizedInput_.runInfo, opType_)) {
        return ge::GRAPH_FAILED;
    }

    normalizedInput_.xDtype = xDesc->GetDataType();
    normalizedInput_.filterDtype = filterDesc->GetDataType();
    normalizedInput_.yDtype = yDesc->GetDataType();
    normalizedInput_.xStorageFormat = xDesc->GetStorageFormat();
    normalizedInput_.filterStorageFormat = filterDesc->GetStorageFormat();
    normalizedInput_.yStorageFormat = yDesc->GetStorageFormat();
    normalizedInput_.xOriginFormat = xDesc->GetOriginFormat();
    normalizedInput_.filterOriginFormat = filterDesc->GetOriginFormat();
    normalizedInput_.yOriginFormat = yDesc->GetOriginFormat();
    if (!CopyShape(xShape->GetStorageShape(), normalizedInput_.xStorageShape) ||
        !CopyShape(filterShape->GetStorageShape(), normalizedInput_.filterStorageShape) ||
        !CopyShape(yShape->GetStorageShape(), normalizedInput_.yStorageShape) ||
        !CopyShape(xShape->GetOriginShape(), normalizedInput_.xOriginShape) ||
        !CopyShape(filterShape->GetOriginShape(), normalizedInput_.filterOriginShape) ||
        !CopyShape(yShape->GetOriginShape(), normalizedInput_.yOriginShape)) {
        return ge::GRAPH_FAILED;
    }

    auto* biasShape = context_->GetOptionalInputShape(kBiasIndex);
    normalizedInput_.hasBias = biasShape != nullptr && biasShape->GetStorageShape().GetShapeSize() != 0;
    if (normalizedInput_.hasBias) {
        auto* biasDesc = context_->GetOptionalInputDesc(kBiasIndex);
        const int64_t biasElements = biasShape->GetStorageShape().GetShapeSize();
        if (biasDesc == nullptr || biasElements <= 0 ||
            biasShape->GetStorageShape().GetDimNum() > kTensorRank ||
            !CopyShape(biasShape->GetStorageShape(), normalizedInput_.biasStorageShape) ||
            !CopyShape(biasShape->GetOriginShape(), normalizedInput_.biasOriginShape)) {
            return ge::GRAPH_FAILED;
        }
        normalizedInput_.biasDtype = biasDesc->GetDataType();
        normalizedInput_.biasStorageFormat = biasDesc->GetStorageFormat();
        normalizedInput_.biasOriginFormat = biasDesc->GetOriginFormat();
    }
    auto* offsetWShape = context_->GetOptionalInputShape(kOffsetWIndex);
    normalizedInput_.hasOffsetW = offsetWShape != nullptr && offsetWShape->GetStorageShape().GetShapeSize() != 0;

    auto* outputPadding = context_->GetAttrs()->GetAttrPointer<gert::ContinuousVector>(kOutputPaddingIndex);
    auto* offsetX = context_->GetAttrs()->GetAttrPointer<int64_t>(kOffsetXIndex);
    auto* enableHf32 = context_->GetAttrs()->GetAttrPointer<bool>(kEnableHf32Index);
    if (outputPadding == nullptr || outputPadding->GetData() == nullptr ||
        outputPadding->GetSize() != kTensorRank || offsetX == nullptr || enableHf32 == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* paddingData = static_cast<const int64_t*>(outputPadding->GetData());
    for (size_t i = 0U; i < kTensorRank; ++i) {
        normalizedInput_.outputPadding[i] = paddingData[i];
    }
    normalizedInput_.offsetX = *offsetX;
    normalizedInput_.enableHf32 = *enableHf32;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Conv3DBackpropInputV2PolyphaseTiling::GetPlatformInfo()
{
    if (context_ == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* compileInfo = context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>();
    auto* platformInfo = context_->GetPlatformInfo();
    if (compileInfo == nullptr || platformInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(platformInfo);
    platformSnapshot_.compileAicNum = compileInfo->core_num;
    platformSnapshot_.aicNum = platform.GetCoreNumAic();
    platformSnapshot_.aivNum = platform.GetCoreNumAiv();
    platformSnapshot_.l1Bytes = compileInfo->l1_size;
    platformSnapshot_.l0ABytes = compileInfo->l0a_size;
    platformSnapshot_.l0BBytes = compileInfo->l0b_size;
    platformSnapshot_.l0CBytes = compileInfo->l0c_size;
    platformSnapshot_.ubBytes = compileInfo->ub_size;
    platformSnapshot_.dataBlockBytes = Ops::Base::GetUbBlockSize(context_);
    platformSnapshot_.vectorRegBytes = platform.GetVecRegLen();
    platformSnapshot_.workspaceBytes = platform.GetLibApiWorkSpaceSize();
    platformSnapshot_.npuArch = compileInfo->npuArch;
    return ge::GRAPH_SUCCESS;
}

bool Conv3DBackpropInputV2PolyphaseTiling::IsCapable()
{
    planValid_ = false;
    cachedPlan_ = {};
    if (opType_ != optiling::OpTypeV2::kConv3DTransposeV2 ||
        !HasPolyphaseContract(normalizedInput_, platformSnapshot_) ||
        !TryBuildPolyphasePlan(normalizedInput_, platformSnapshot_, cachedPlan_) ||
        cachedPlan_.branch != requiredBranch_ ||
        !HasRepresentableGmAccess(normalizedInput_, &cachedPlan_)) {
        return false;
    }
    planValid_ = true;
    return true;
}

ge::graphStatus Conv3DBackpropInputV2PolyphaseTiling::DoOpTiling()
{
    return planValid_ && Serialize(normalizedInput_, cachedPlan_, tilingData_) ?
        ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
}

ge::graphStatus Conv3DBackpropInputV2PolyphaseTiling::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

uint64_t Conv3DBackpropInputV2PolyphaseTiling::GetTilingKey() const
{
    return requiredBranch_ == Conv3DPolyphaseContract::kBranchDenseNzIngress ?
        Conv3DPolyphaseContract::kDenseBiasTilingKey : Conv3DPolyphaseContract::kDepthwiseTilingKey;
}

ge::graphStatus Conv3DBackpropInputV2PolyphaseTiling::GetWorkspaceSize()
{
    size_t* workspaces = context_ == nullptr ? nullptr : context_->GetWorkspaceSizes(1);
    if (workspaces == nullptr || platformSnapshot_.workspaceBytes > std::numeric_limits<size_t>::max()) {
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = static_cast<size_t>(platformSnapshot_.workspaceBytes);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Conv3DBackpropInputV2PolyphaseTiling::PostTiling()
{
    if (!planValid_ || context_ == nullptr || context_->GetRawTilingData() == nullptr ||
        context_->GetRawTilingData()->GetData() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const size_t dataSize = tilingData_.GetDataSize();
    const auto rawAddress = reinterpret_cast<uintptr_t>(context_->GetRawTilingData()->GetData());
    if (rawAddress % alignof(uint64_t) != 0U || dataSize % sizeof(uint64_t) != 0U ||
        dataSize > context_->GetRawTilingData()->GetCapacity()) {
        return ge::GRAPH_FAILED;
    }
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(),
                             context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(dataSize);
    context_->SetBlockDim(cachedPlan_.coreNum);
    if (context_->SetScheduleMode(Conv3DPolyphaseContract::kCrossCoreBatchScheduleMode) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace Conv
} // namespace NN
} // namespace Ops
