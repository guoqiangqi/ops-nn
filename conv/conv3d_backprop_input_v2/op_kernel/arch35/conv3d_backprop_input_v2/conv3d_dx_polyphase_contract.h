/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Conv3DTransposeV2 polyphase 的 Host/Device 公共合同。
 */
#ifndef CONV3D_DX_POLYPHASE_CONTRACT_H
#define CONV3D_DX_POLYPHASE_CONTRACT_H

#include <cstdint>

#include "conv3d_dx_safe_math.h"

#define CONV3D_DX_POLYPHASE_LOAD_B2 4
#define CONV3D_DX_POLYPHASE_KERNEL_SPLIT 0
#define CONV3D_DX_POLYPHASE_GROUP_MODE 0
#define CONV3D_DX_POLYPHASE_IS_BASIC 1
#define CONV3D_DX_POLYPHASE_DEPTHWISE_LOAD_B1 5
#define CONV3D_DX_POLYPHASE_DENSE_BIAS_LOAD_B1 6

namespace Conv3DPolyphaseContract {

#if defined(__CCE_AICORE__)
#define CONV3D_POLYPHASE_CONTRACT_INLINE __aicore__ inline
#else
#define CONV3D_POLYPHASE_CONTRACT_INLINE inline
#endif

constexpr uint8_t kAbiVersion = 2U;
constexpr uint8_t kCoarseFilterAbiVersion = 3U;
constexpr uint8_t kBranchS2Preserve = 1U;
constexpr uint8_t kBranchGroupRetile = 2U;
constexpr uint8_t kBranchDenseNzReuse = 3U;
constexpr uint8_t kBranchDenseNzIngress = 4U;
constexpr uint8_t kAllPhaseB1 = 1U;
constexpr uint8_t kOnePhaseB1 = 2U;
constexpr uint8_t kPostBias = 1U;
constexpr uint8_t kPolyphaseStrideMin = 2U;
constexpr uint8_t kPolyphaseStrideMax = 5U;
constexpr uint8_t kAivPerAic = 2U;
constexpr uint16_t kBaseN = 16U;
constexpr uint8_t kB1Pbuffer = 2U;
// 以下为 LoadData/MMAD/Fixpipe 字段与分配合同，不是平台容量。
constexpr uint32_t kL0ABankAlignBytes = 512U;
constexpr uint32_t kL0CBankAlignBytes = 1024U;
constexpr uint32_t kMmadKFieldMax = 4095U;
constexpr uint32_t kLoadDataFractalCountMax = 255U;
constexpr uint32_t kLoadDataA1WFieldMax = 65535U;
constexpr uint32_t kMaxStripeCandidates = kLoadDataA1WFieldMax / kBaseN;
constexpr uint32_t kCrossCoreBatchScheduleMode = 1U;
constexpr uint8_t kL0Pbuffer = 2U;
constexpr uint8_t kCoarseL0Pbuffer = 1U;
constexpr uint8_t kL0CSingleBuffer = 1U;
constexpr uint8_t kL1SingleBuffer = 1U;

constexpr uint8_t kLoadB2 = CONV3D_DX_POLYPHASE_LOAD_B2;
constexpr uint8_t kKernelSplit = CONV3D_DX_POLYPHASE_KERNEL_SPLIT;
constexpr uint8_t kGroupMode = CONV3D_DX_POLYPHASE_GROUP_MODE;
constexpr bool kIsBasic = CONV3D_DX_POLYPHASE_IS_BASIC != 0;
constexpr uint8_t kDepthwiseLoadB1 = CONV3D_DX_POLYPHASE_DEPTHWISE_LOAD_B1;
constexpr uint8_t kDenseBiasLoadB1 = CONV3D_DX_POLYPHASE_DENSE_BIAS_LOAD_B1;

constexpr uint32_t kReservedCount = 4U;
constexpr uint32_t kReservedAbiIndex = 0U;
constexpr uint32_t kReservedBranchIndex = 1U;
constexpr uint32_t kReservedResidencyIndex = 2U;
constexpr uint32_t kReservedFlagsIndex = 3U;
constexpr uint8_t kNoBiasLayoutVersion = 0U;
constexpr uint8_t kBankLocalEpilogueLayoutVersion = 1U;
constexpr uint8_t kPostBiasFlag = 1U << 0U;
constexpr uint8_t kBankLocalLayoutFlag = 1U << 1U;
constexpr uint8_t kCoarseFilterFlag = 1U << 2U;
constexpr uint32_t kCoarseBaseKMax = 1024U;
constexpr uint32_t kCoarseChannelTileMax = 512U;
constexpr uint32_t kCoarseOutputChannelTile = 32U;

static_assert((kCoarseFilterFlag & (kPostBiasFlag | kBankLocalLayoutFlag)) == 0U,
              "coarse filter flag overlaps legacy flags");

static constexpr bool IsDepthwiseSelectorTuple(uint8_t loadB2, uint8_t kernelSplit, uint8_t groupMode,
                                               bool isBasic, uint8_t loadB1)
{
    return loadB2 == kLoadB2 && kernelSplit == kKernelSplit &&
           groupMode == kGroupMode && isBasic == kIsBasic && loadB1 == kDepthwiseLoadB1;
}

static constexpr bool IsDenseBiasSelectorTuple(uint8_t loadB2, uint8_t kernelSplit, uint8_t groupMode,
                                               bool isBasic, uint8_t loadB1)
{
    return loadB2 == kLoadB2 && kernelSplit == kKernelSplit &&
           groupMode == kGroupMode && isBasic == kIsBasic && loadB1 == kDenseBiasLoadB1;
}

static constexpr bool IsNoUserWorkspaceSelector(uint8_t loadB2, uint8_t kernelSplit, uint8_t groupMode,
                                                bool isBasic, uint8_t loadB1)
{
    return IsDepthwiseSelectorTuple(loadB2, kernelSplit, groupMode, isBasic, loadB1) ||
           IsDenseBiasSelectorTuple(loadB2, kernelSplit, groupMode, isBasic, loadB1);
}

CONV3D_POLYPHASE_CONTRACT_INLINE uint8_t PackFlags(
    bool postBias, uint8_t layoutVersion, bool coarseFilter = false)
{
    return static_cast<uint8_t>((postBias ? kPostBiasFlag : 0U) |
                                (layoutVersion == kBankLocalEpilogueLayoutVersion ?
                                     kBankLocalLayoutFlag : 0U) |
                                (coarseFilter ? kCoarseFilterFlag : 0U));
}

CONV3D_POLYPHASE_CONTRACT_INLINE uint8_t GetPostBias(uint8_t flags)
{
    return (flags & kPostBiasFlag) != 0U ? kPostBias : 0U;
}

CONV3D_POLYPHASE_CONTRACT_INLINE uint8_t GetLayoutVersion(uint8_t flags)
{
    return (flags & kBankLocalLayoutFlag) != 0U ?
        kBankLocalEpilogueLayoutVersion : kNoBiasLayoutVersion;
}

CONV3D_POLYPHASE_CONTRACT_INLINE bool IsCoarseFilter(uint8_t flags)
{
    return (flags & kCoarseFilterFlag) != 0U;
}

CONV3D_POLYPHASE_CONTRACT_INLINE bool IsSupportedStride(uint32_t stride)
{
    return stride >= kPolyphaseStrideMin && stride <= kPolyphaseStrideMax;
}

CONV3D_POLYPHASE_CONTRACT_INLINE bool IsSupportedBranch(uint32_t branch)
{
    return branch == kBranchS2Preserve || branch == kBranchDenseNzIngress;
}

CONV3D_POLYPHASE_CONTRACT_INLINE bool IsNoBiasLaunch(
    bool biasIsNull, uint32_t abiVersion, uint32_t branch, uint32_t postBias,
    uint32_t isBiasFullLoad)
{
    return biasIsNull && abiVersion == kAbiVersion && IsSupportedBranch(branch) &&
           branch == kBranchS2Preserve && postBias == 0U && isBiasFullLoad == 0U;
}

CONV3D_POLYPHASE_CONTRACT_INLINE bool IsSupportedLaunch(
    bool biasIsNull, uint32_t abiVersion, uint32_t branch, uint32_t postBias,
    uint32_t isBiasFullLoad, uint32_t layoutVersion, bool coarseFilter = false)
{
    const bool validAbi = coarseFilter ? abiVersion == kCoarseFilterAbiVersion :
                                         abiVersion == kAbiVersion;
    if (!validAbi || !IsSupportedBranch(branch)) {
        return false;
    }
    if (coarseFilter && branch != kBranchDenseNzIngress) {
        return false;
    }
    if (branch == kBranchS2Preserve) {
        return biasIsNull && postBias == 0U && isBiasFullLoad == 0U &&
               layoutVersion == kNoBiasLayoutVersion;
    }
    return postBias == (biasIsNull ? 0U : kPostBias) &&
           isBiasFullLoad == (biasIsNull ? 0U : 1U) &&
           layoutVersion == kBankLocalEpilogueLayoutVersion;
}

constexpr uint64_t kUint64Max = ~static_cast<uint64_t>(0U);
constexpr uint64_t kUint32Max = (static_cast<uint64_t>(1U) << 32U) - 1U;
constexpr uint64_t kUint16Max = (static_cast<uint64_t>(1U) << 16U) - 1U;
constexpr uint64_t kInt64Max = (static_cast<uint64_t>(1U) << 63U) - 1U;

struct PolyphaseCapacitySnapshot {
    uint64_t l1Bytes = 0U;
    uint64_t l0ABytes = 0U;
    uint64_t l0BBytes = 0U;
    uint64_t l0CBytes = 0U;
    uint64_t ubBytes = 0U;
    uint64_t dataBlockBytes = 0U;
    uint64_t vectorRegBytes = 0U;
};

struct PolyphaseLayoutInput {
    uint32_t branch = 0U;
    uint32_t stride = 0U;
    uint32_t q = 0U;
    uint64_t xChannels = 0U;
    uint64_t baseM = 0U;
    uint64_t baseK = 0U;
    uint64_t singleCoreM = 0U;
    uint32_t residencyMode = 0U;
};

struct CoarseFilterLayoutInput {
    uint32_t branch = 0U;
    uint32_t stride = 0U;
    uint32_t q = 0U;
    uint64_t kernelWidth = 0U;
    uint64_t xChannels = 0U;
    uint64_t yChannels = 0U;
    uint64_t baseM = 0U;
    uint64_t baseK = 0U;
    uint64_t singleCoreM = 0U;
    uint32_t mDim = 0U;
    uint32_t residencyMode = 0U;
};

struct PolyphaseMemoryLayout {
    uint64_t alignedXChannels = 0U;
    uint64_t kCompact = 0U;
    uint64_t a1Width = 0U;
    uint64_t a1Bytes = 0U;
    uint64_t b1OffsetBytes = 0U;
    uint64_t phaseB1Bytes = 0U;
    uint64_t b1BankBytes = 0U;
    uint64_t b1Bytes = 0U;
    uint64_t l1NeedBytes = 0U;
    uint64_t channelTile = 0U;
    uint64_t a2BankBytes = 0U;
    uint64_t b2BankBytes = 0U;
    uint64_t l0ANeedBytes = 0U;
    uint64_t l0BNeedBytes = 0U;
    uint64_t l0CNeedBytes = 0U;
    uint64_t aiv1NeedBytes = 0U;
    uint64_t outputM = 0U;
    uint64_t phaseElements = 0U;
    uint64_t validRowElements = 0U;
    uint64_t storedRowElements = 0U;
    uint64_t sourceOffsetBytes = 0U;
    uint64_t sourceBytes = 0U;
    uint64_t phaseBf16OffsetBytes = 0U;
    uint64_t phaseBf16Bytes = 0U;
    uint64_t outputOffsetBytes = 0U;
    uint64_t outputBytes = 0U;
    uint64_t biasOffsetBytes = 0U;
    uint64_t biasBytes = 0U;
    uint64_t indexOffsetBytes = 0U;
    uint64_t indexBytes = 0U;
    uint64_t outputBankPitchBytes = 0U;
    uint64_t aiv0NeedBytes = 0U;
};

CONV3D_POLYPHASE_CONTRACT_INLINE bool TryAppendRegion(
    uint64_t bytes, uint64_t& cursor, uint64_t& offset)
{
    offset = cursor;
    return Conv3DDxSafeMath::TryAddU64(cursor, bytes, cursor);
}

// Host 与 Device 共用同一账本，容量只来自调用方的平台快照。
CONV3D_POLYPHASE_CONTRACT_INLINE bool TryDeriveMemoryLayout(
    const PolyphaseLayoutInput& input, const PolyphaseCapacitySnapshot& capacity,
    PolyphaseMemoryLayout& layout)
{
    layout = {};
    const bool dense = input.branch == kBranchDenseNzIngress;
    const bool depthwise = input.branch == kBranchS2Preserve;
    if ((!dense && !depthwise) || input.stride < kPolyphaseStrideMin ||
        input.stride > kPolyphaseStrideMax || input.q == 0U || input.xChannels == 0U ||
        input.baseM == 0U || input.baseK == 0U || input.singleCoreM == 0U ||
        input.singleCoreM % input.baseM != 0U || input.baseM % kBaseN != 0U ||
        capacity.l1Bytes == 0U || capacity.l0ABytes == 0U || capacity.l0BBytes == 0U ||
        capacity.l0CBytes == 0U || capacity.ubBytes == 0U || capacity.dataBlockBytes == 0U ||
        capacity.vectorRegBytes == 0U || capacity.vectorRegBytes % sizeof(uint16_t) != 0U ||
        (dense && input.q != 2U) ||
        (input.residencyMode != kAllPhaseB1 && input.residencyMode != kOnePhaseB1)) {
        return false;
    }

    uint64_t denseKStep = 0U;
    if (dense && (!Conv3DDxSafeMath::TryMulU64(input.q, kBaseN, denseKStep) ||
                  input.baseK % denseKStep != 0U)) {
        return false;
    }

    const uint64_t vectorBf16 = capacity.vectorRegBytes / sizeof(uint16_t);
    const uint64_t xChannels = dense ? input.xChannels : kBaseN;
    uint64_t alignedStripe = 0U;
    uint64_t phaseB1Elements = 0U;
    uint64_t raw = 0U;
    uint64_t residentPhases = input.residencyMode == kAllPhaseB1 ? input.stride : 1U;
    if (!Conv3DDxSafeMath::TryCeilAlignU64(xChannels, kBaseN, layout.alignedXChannels) ||
        !Conv3DDxSafeMath::TryMulU64(layout.alignedXChannels, input.q, layout.kCompact) ||
        !Conv3DDxSafeMath::TryCeilAlignU64(input.singleCoreM, kBaseN, alignedStripe) ||
        !Conv3DDxSafeMath::TryAddU64(alignedStripe, input.q - 1U, layout.a1Width) ||
        layout.a1Width > kLoadDataA1WFieldMax ||
        !Conv3DDxSafeMath::TryMulU64(layout.alignedXChannels, layout.a1Width, raw) ||
        !Conv3DDxSafeMath::TryMulU64(raw, sizeof(uint16_t), raw) ||
        !Conv3DDxSafeMath::TryCeilAlignU64(raw, capacity.dataBlockBytes, layout.a1Bytes) ||
        !Conv3DDxSafeMath::TryMulU64(kBaseN, layout.kCompact, phaseB1Elements) ||
        !Conv3DDxSafeMath::TryMulU64(phaseB1Elements, sizeof(uint16_t), raw) ||
        !Conv3DDxSafeMath::TryCeilAlignU64(raw, capacity.dataBlockBytes,
                                          layout.phaseB1Bytes) ||
        !Conv3DDxSafeMath::TryMulU64(layout.phaseB1Bytes, residentPhases, layout.b1BankBytes) ||
        !Conv3DDxSafeMath::TryMulU64(layout.b1BankBytes, kB1Pbuffer, layout.b1Bytes)) {
        return false;
    }
    layout.b1OffsetBytes = layout.a1Bytes;
    if (!Conv3DDxSafeMath::TryAddU64(layout.a1Bytes, layout.b1Bytes, layout.l1NeedBytes) ||
        !Conv3DDxSafeMath::TryCeilAlignU64(
            layout.l1NeedBytes, capacity.dataBlockBytes, layout.l1NeedBytes)) {
        return false;
    }

    layout.channelTile = dense ? input.baseK / input.q : input.baseK;
    uint64_t l0AElements = 0U;
    uint64_t l0BElements = 0U;
    uint64_t l0CElements = 0U;
    if (layout.channelTile == 0U || (dense && layout.channelTile > layout.alignedXChannels) ||
        !Conv3DDxSafeMath::TryMulU64(input.baseM, layout.channelTile, l0AElements) ||
        !Conv3DDxSafeMath::TryMulU64(l0AElements, sizeof(uint16_t), raw) ||
        !Conv3DDxSafeMath::TryCeilAlignU64(raw, kL0ABankAlignBytes, layout.a2BankBytes) ||
        !Conv3DDxSafeMath::TryMulU64(kBaseN, layout.channelTile, l0BElements) ||
        !Conv3DDxSafeMath::TryMulU64(l0BElements, sizeof(uint16_t), raw) ||
        !Conv3DDxSafeMath::TryCeilAlignU64(raw, kL0ABankAlignBytes, layout.b2BankBytes) ||
        !Conv3DDxSafeMath::TryMulU64(layout.a2BankBytes, kL0Pbuffer, layout.l0ANeedBytes) ||
        !Conv3DDxSafeMath::TryMulU64(layout.b2BankBytes, kL0Pbuffer, layout.l0BNeedBytes) ||
        !Conv3DDxSafeMath::TryMulU64(input.baseM, kBaseN, l0CElements) ||
        !Conv3DDxSafeMath::TryMulU64(l0CElements, sizeof(float), raw) ||
        !Conv3DDxSafeMath::TryCeilAlignU64(raw, kL0CBankAlignBytes, layout.l0CNeedBytes)) {
        return false;
    }

    if (dense) {
        layout.aiv1NeedBytes = layout.phaseB1Bytes;
    } else {
        if (!Conv3DDxSafeMath::TryMulU64(layout.phaseB1Bytes, 2U, layout.aiv1NeedBytes) ||
            !Conv3DDxSafeMath::TryAddU64(
                layout.aiv1NeedBytes, capacity.vectorRegBytes, layout.aiv1NeedBytes)) {
            return false;
        }
    }

    layout.outputM = input.residencyMode == kAllPhaseB1 ? input.baseM : alignedStripe;
    if (!Conv3DDxSafeMath::TryMulU64(input.stride, kBaseN, layout.phaseElements) ||
        !Conv3DDxSafeMath::TryMulU64(layout.phaseElements, layout.outputM, layout.phaseElements) ||
        !Conv3DDxSafeMath::TryMulU64(input.stride, layout.outputM, layout.validRowElements)) {
        return false;
    }
    layout.storedRowElements = input.stride == 2U ? layout.validRowElements : 0U;
    if (input.stride != 2U &&
        !Conv3DDxSafeMath::TryCeilAlignU64(
            layout.validRowElements, vectorBf16, layout.storedRowElements)) {
        return false;
    }
    if (layout.storedRowElements > kUint16Max || layout.phaseElements > kUint16Max) {
        return false;
    }

    uint64_t cursor = 0U;
    const uint64_t sourceElementBytes = dense ? sizeof(float) : sizeof(uint16_t);
    if (!Conv3DDxSafeMath::TryMulU64(layout.phaseElements, sourceElementBytes, raw) ||
        !Conv3DDxSafeMath::TryCeilAlignU64(raw, capacity.dataBlockBytes,
                                          layout.sourceBytes) ||
        !TryAppendRegion(layout.sourceBytes, cursor, layout.sourceOffsetBytes)) {
        return false;
    }
    if (dense) {
        if (!Conv3DDxSafeMath::TryMulU64(layout.phaseElements, sizeof(uint16_t), raw) ||
            !Conv3DDxSafeMath::TryCeilAlignU64(raw, capacity.dataBlockBytes,
                                              layout.phaseBf16Bytes) ||
            !TryAppendRegion(layout.phaseBf16Bytes, cursor, layout.phaseBf16OffsetBytes)) {
            return false;
        }
    } else {
        layout.phaseBf16OffsetBytes = layout.sourceOffsetBytes;
        layout.phaseBf16Bytes = layout.sourceBytes;
    }
    if (!Conv3DDxSafeMath::TryMulU64(kBaseN, layout.storedRowElements, raw) ||
        !Conv3DDxSafeMath::TryMulU64(raw, sizeof(uint16_t), raw) ||
        !Conv3DDxSafeMath::TryCeilAlignU64(raw, capacity.dataBlockBytes, layout.outputBytes) ||
        !TryAppendRegion(layout.outputBytes, cursor, layout.outputOffsetBytes)) {
        return false;
    }
    if (dense) {
        if (!Conv3DDxSafeMath::TryMulU64(kBaseN, sizeof(float), raw) ||
            !Conv3DDxSafeMath::TryCeilAlignU64(raw, capacity.dataBlockBytes, layout.biasBytes) ||
            !TryAppendRegion(layout.biasBytes, cursor, layout.biasOffsetBytes)) {
            return false;
        }
    } else {
        layout.biasOffsetBytes = cursor;
    }
    if (input.stride != 2U) {
        if (!Conv3DDxSafeMath::TryMulU64(layout.storedRowElements, sizeof(uint16_t), raw) ||
            !Conv3DDxSafeMath::TryCeilAlignU64(raw, capacity.dataBlockBytes,
                                              layout.indexBytes) ||
            !TryAppendRegion(layout.indexBytes, cursor, layout.indexOffsetBytes)) {
            return false;
        }
    } else {
        layout.indexOffsetBytes = cursor;
    }
    if (!Conv3DDxSafeMath::TryCeilAlignU64(
            cursor, capacity.dataBlockBytes, layout.outputBankPitchBytes) ||
        !Conv3DDxSafeMath::TryMulU64(
            layout.outputBankPitchBytes, 2U, layout.aiv0NeedBytes)) {
        return false;
    }

    return layout.l1NeedBytes <= capacity.l1Bytes &&
           layout.l0ANeedBytes <= capacity.l0ABytes &&
           layout.l0BNeedBytes <= capacity.l0BBytes &&
           layout.l0CNeedBytes <= capacity.l0CBytes &&
           layout.aiv1NeedBytes <= capacity.ubBytes &&
           layout.aiv0NeedBytes <= capacity.ubBytes &&
           layout.outputBankPitchBytes % capacity.dataBlockBytes == 0U;
}

// Coarse 模式只把一个输入通道块的原始 Kw 权重搬入一个 B1 bank。
// 输出 UB 布局沿用 legacy dense 路径，L1/L0C 账本在这里按 coarse 协议重算。
CONV3D_POLYPHASE_CONTRACT_INLINE bool TryDeriveCoarseFilterLayout(
    const CoarseFilterLayoutInput& input, const PolyphaseCapacitySnapshot& capacity,
    PolyphaseMemoryLayout& layout)
{
    layout = {};
    if (input.branch != kBranchDenseNzIngress || !IsSupportedStride(input.stride) ||
        input.q != 2U || input.kernelWidth != static_cast<uint64_t>(input.stride) * input.q ||
        input.xChannels == 0U || input.yChannels == 0U ||
        input.xChannels % kBaseN != 0U ||
        input.baseM == 0U || input.baseM % kBaseN != 0U ||
        input.singleCoreM < input.baseM || input.singleCoreM % input.baseM != 0U ||
        (input.mDim != 1U && input.singleCoreM != input.baseM) ||
        input.baseK == 0U || input.baseK > kCoarseBaseKMax ||
        input.baseK % input.q != 0U ||
        input.baseK / input.q > kCoarseChannelTileMax ||
        (input.baseK / input.q) % kBaseN != 0U ||
        input.residencyMode != kOnePhaseB1 ||
        capacity.l1Bytes == 0U || capacity.l0ABytes == 0U ||
        capacity.l0BBytes == 0U || capacity.l0CBytes == 0U ||
        capacity.ubBytes == 0U || capacity.dataBlockBytes == 0U ||
        capacity.vectorRegBytes == 0U) {
        return false;
    }

    const PolyphaseCapacitySnapshot unlimited{
        kUint64Max, kUint64Max, kUint64Max, kUint64Max, kUint64Max,
        capacity.dataBlockBytes, capacity.vectorRegBytes};
    const PolyphaseLayoutInput legacyInput{
        input.branch, input.stride, input.q, input.xChannels, input.baseM,
        input.baseK, input.baseM, input.residencyMode};
    if (!TryDeriveMemoryLayout(legacyInput, unlimited, layout)) {
        return false;
    }

    layout.channelTile = input.baseK / input.q;
    const uint64_t vectorBf16 = capacity.vectorRegBytes / sizeof(uint16_t);
    uint64_t raw = 0U;
    uint64_t phaseCBytes = 0U;
    if (!Conv3DDxSafeMath::TryMulU64(layout.channelTile, input.kernelWidth, raw) ||
        !Conv3DDxSafeMath::TryMulU64(raw, kCoarseOutputChannelTile, raw) ||
        !Conv3DDxSafeMath::TryMulU64(raw, sizeof(uint16_t), raw) ||
        !Conv3DDxSafeMath::TryCeilAlignU64(raw, capacity.dataBlockBytes,
                                          layout.phaseB1Bytes) ||
        !Conv3DDxSafeMath::TryMulU64(layout.phaseB1Bytes, kB1Pbuffer,
                                    layout.b1Bytes) ||
        !Conv3DDxSafeMath::TryAddU64(layout.a1Bytes, layout.b1Bytes,
                                    layout.l1NeedBytes) ||
        !Conv3DDxSafeMath::TryCeilAlignU64(
            layout.l1NeedBytes, capacity.dataBlockBytes, layout.l1NeedBytes) ||
        !Conv3DDxSafeMath::TryMulU64(kCoarseOutputChannelTile, layout.channelTile, raw) ||
        !Conv3DDxSafeMath::TryMulU64(raw, sizeof(uint16_t), raw) ||
        !Conv3DDxSafeMath::TryCeilAlignU64(
            raw, kL0ABankAlignBytes, layout.b2BankBytes) ||
        !Conv3DDxSafeMath::TryMulU64(
            layout.b2BankBytes, kL0Pbuffer, layout.l0BNeedBytes) ||
        !Conv3DDxSafeMath::TryMulU64(
            input.baseM, kCoarseOutputChannelTile, phaseCBytes) ||
        !Conv3DDxSafeMath::TryMulU64(phaseCBytes, sizeof(float), phaseCBytes) ||
        !Conv3DDxSafeMath::TryCeilAlignU64(
            phaseCBytes, kL0CBankAlignBytes, phaseCBytes) ||
        !Conv3DDxSafeMath::TryMulU64(
            phaseCBytes, input.stride, layout.l0CNeedBytes)) {
        layout = {};
        return false;
    }
    layout.b1OffsetBytes = layout.a1Bytes;
    layout.b1BankBytes = layout.phaseB1Bytes;
    layout.aiv1NeedBytes = 0U;
    // Coarse K uses one L0A/L0B bank.  The loop waits for each MMAD before
    // reusing the bank, so a second bank consumes capacity without overlap.
    layout.l0ANeedBytes = layout.a2BankBytes;
    layout.l0BNeedBytes = layout.b2BankBytes;

    // N=32 halves the task count and MMAD instruction count.  Its complete
    // dense epilogue fits one UB bank, so coarse mode serializes AIC/AIV0 on
    // that bank instead of reserving two oversized banks.
    layout.outputM = input.baseM;
    if (!Conv3DDxSafeMath::TryMulU64(
            input.stride, kCoarseOutputChannelTile, layout.phaseElements) ||
        !Conv3DDxSafeMath::TryMulU64(
            layout.phaseElements, input.baseM, layout.phaseElements) ||
        !Conv3DDxSafeMath::TryMulU64(
            input.stride, input.baseM, layout.validRowElements) ||
        !Conv3DDxSafeMath::TryCeilAlignU64(
            layout.validRowElements, vectorBf16, layout.storedRowElements)) {
        layout = {};
        return false;
    }

    uint64_t cursor = 0U;
    if (!Conv3DDxSafeMath::TryMulU64(layout.phaseElements, sizeof(float), raw) ||
        !Conv3DDxSafeMath::TryCeilAlignU64(
            raw, capacity.dataBlockBytes, layout.sourceBytes) ||
        !TryAppendRegion(layout.sourceBytes, cursor, layout.sourceOffsetBytes) ||
        !Conv3DDxSafeMath::TryMulU64(layout.phaseElements, sizeof(uint16_t), raw) ||
        !Conv3DDxSafeMath::TryCeilAlignU64(
            raw, capacity.dataBlockBytes, layout.phaseBf16Bytes) ||
        !TryAppendRegion(layout.phaseBf16Bytes, cursor, layout.phaseBf16OffsetBytes) ||
        !Conv3DDxSafeMath::TryMulU64(
            kCoarseOutputChannelTile, layout.storedRowElements, raw) ||
        !Conv3DDxSafeMath::TryMulU64(raw, sizeof(uint16_t), raw) ||
        !Conv3DDxSafeMath::TryCeilAlignU64(
            raw, capacity.dataBlockBytes, layout.outputBytes) ||
        !TryAppendRegion(layout.outputBytes, cursor, layout.outputOffsetBytes) ||
        !Conv3DDxSafeMath::TryMulU64(
            kCoarseOutputChannelTile, sizeof(float), raw) ||
        !Conv3DDxSafeMath::TryCeilAlignU64(
            raw, capacity.dataBlockBytes, layout.biasBytes) ||
        !TryAppendRegion(layout.biasBytes, cursor, layout.biasOffsetBytes) ||
        !Conv3DDxSafeMath::TryMulU64(
            layout.storedRowElements, sizeof(uint16_t), raw) ||
        !Conv3DDxSafeMath::TryCeilAlignU64(
            raw, capacity.dataBlockBytes, layout.indexBytes) ||
        !TryAppendRegion(layout.indexBytes, cursor, layout.indexOffsetBytes) ||
        !Conv3DDxSafeMath::TryCeilAlignU64(
            cursor, capacity.dataBlockBytes, layout.outputBankPitchBytes)) {
        layout = {};
        return false;
    }
    layout.aiv0NeedBytes = layout.outputBankPitchBytes;
    return layout.l1NeedBytes <= capacity.l1Bytes &&
           layout.l0ANeedBytes <= capacity.l0ABytes &&
           layout.l0BNeedBytes <= capacity.l0BBytes &&
           layout.l0CNeedBytes <= capacity.l0CBytes &&
           layout.aiv0NeedBytes <= capacity.ubBytes &&
           layout.outputBankPitchBytes % capacity.dataBlockBytes == 0U;
}

struct TensorAccessProof {
    uint64_t batchStrideElements = 0U;
    uint64_t elementCount = 0U;
    uint64_t maxElementOffset = 0U;
    uint64_t byteCount = 0U;
    uint64_t lastByteOffset = 0U;
};

struct PolyphaseGmAccessProof {
    TensorAccessProof x;
    TensorAccessProof filter;
    TensorAccessProof y;
    TensorAccessProof bias;
};

CONV3D_POLYPHASE_CONTRACT_INLINE bool TryProveNcdhwTensorAccess(
    uint64_t batch, uint64_t channels, uint64_t width, uint64_t elementBytes,
    TensorAccessProof& proof)
{
    proof = {};
    uint64_t lastBatchOffset = 0U;
    uint64_t lastChannelOffset = 0U;
    uint64_t maxElementOffset = 0U;
    uint64_t lastByteOffset = 0U;
    if (batch == 0U || channels == 0U || width == 0U || elementBytes == 0U ||
        !Conv3DDxSafeMath::TryMulU64(channels, width, proof.batchStrideElements) ||
        !Conv3DDxSafeMath::TryMulU64(batch, proof.batchStrideElements, proof.elementCount) ||
        !Conv3DDxSafeMath::TrySubU64(batch, 1U, lastBatchOffset) ||
        !Conv3DDxSafeMath::TryMulU64(lastBatchOffset, proof.batchStrideElements, lastBatchOffset) ||
        !Conv3DDxSafeMath::TrySubU64(channels, 1U, lastChannelOffset) ||
        !Conv3DDxSafeMath::TryMulU64(lastChannelOffset, width, lastChannelOffset) ||
        !Conv3DDxSafeMath::TryAddU64(lastBatchOffset, lastChannelOffset, maxElementOffset) ||
        !Conv3DDxSafeMath::TryAddU64(maxElementOffset, width - 1U, maxElementOffset) ||
        !Conv3DDxSafeMath::TryMulU64(proof.elementCount, elementBytes, proof.byteCount) ||
        !Conv3DDxSafeMath::TryMulU64(maxElementOffset, elementBytes, lastByteOffset) ||
        !Conv3DDxSafeMath::TryAddU64(lastByteOffset, elementBytes - 1U, lastByteOffset) ||
        maxElementOffset >= proof.elementCount || lastByteOffset >= proof.byteCount) {
        proof = {};
        return false;
    }
    proof.maxElementOffset = maxElementOffset;
    proof.lastByteOffset = lastByteOffset;
    return true;
}

CONV3D_POLYPHASE_CONTRACT_INLINE bool TryProvePolyphaseGmAccess(
    uint64_t batch, uint64_t xChannels, uint64_t yChannels, uint64_t groups,
    uint64_t xWidth, uint64_t yWidth, uint64_t kernelWidth,
    uint64_t xElementBytes, uint64_t filterElementBytes, uint64_t yElementBytes,
    PolyphaseGmAccessProof& proof)
{
    proof = {};
    if (groups == 0U || xChannels == 0U || yChannels == 0U ||
        xChannels % groups != 0U || yChannels % groups != 0U ||
        !TryProveNcdhwTensorAccess(batch, xChannels, xWidth, xElementBytes, proof.x) ||
        !TryProveNcdhwTensorAccess(
            xChannels, yChannels / groups, kernelWidth, filterElementBytes, proof.filter) ||
        !TryProveNcdhwTensorAccess(batch, yChannels, yWidth, yElementBytes, proof.y)) {
        proof = {};
        return false;
    }
    return true;
}

CONV3D_POLYPHASE_CONTRACT_INLINE bool TryProvePolyphaseGmAccess(
    uint64_t batch, uint64_t xChannels, uint64_t yChannels, uint64_t groups,
    uint64_t xWidth, uint64_t yWidth, uint64_t kernelWidth,
    uint64_t xElementBytes, uint64_t filterElementBytes, uint64_t yElementBytes,
    bool hasBias, uint64_t biasElementBytes, PolyphaseGmAccessProof& proof)
{
    if (!TryProvePolyphaseGmAccess(
            batch, xChannels, yChannels, groups, xWidth, yWidth, kernelWidth,
            xElementBytes, filterElementBytes, yElementBytes, proof)) {
        return false;
    }
    if (!hasBias) {
        return true;
    }
    if (!TryProveNcdhwTensorAccess(1U, 1U, yChannels, biasElementBytes, proof.bias)) {
        proof = {};
        return false;
    }
    return true;
}

CONV3D_POLYPHASE_CONTRACT_INLINE bool TryNcdhwElementOffset(
    uint64_t batchIndex, uint64_t channelIndex, uint64_t position,
    uint64_t batch, uint64_t channels, uint64_t width,
    uint64_t verifiedBatchStride, uint64_t verifiedElementCount, uint64_t& offset)
{
    uint64_t expectedBatchStride = 0U;
    uint64_t batchOffset = 0U;
    uint64_t channelOffset = 0U;
    offset = 0U;
    return batchIndex < batch && channelIndex < channels && position < width &&
           Conv3DDxSafeMath::TryMulU64(channels, width, expectedBatchStride) &&
           expectedBatchStride == verifiedBatchStride &&
           Conv3DDxSafeMath::TryMulU64(batchIndex, verifiedBatchStride, batchOffset) &&
           Conv3DDxSafeMath::TryMulU64(channelIndex, width, channelOffset) &&
           Conv3DDxSafeMath::TryAddU64(batchOffset, channelOffset, offset) &&
           Conv3DDxSafeMath::TryAddU64(offset, position, offset) && offset < verifiedElementCount;
}

CONV3D_POLYPHASE_CONTRACT_INLINE bool TryNcdhwElementRange(
    uint64_t batchIndex, uint64_t channelIndex, uint64_t position,
    uint64_t channelCount, uint64_t widthCount, uint64_t batch, uint64_t channels,
    uint64_t width, uint64_t verifiedBatchStride, uint64_t verifiedElementCount,
    uint64_t& offset)
{
    uint64_t lastChannel = 0U;
    uint64_t lastPosition = 0U;
    uint64_t lastOffset = 0U;
    return channelCount != 0U && widthCount != 0U &&
           Conv3DDxSafeMath::TryAddU64(channelIndex, channelCount - 1U, lastChannel) &&
           Conv3DDxSafeMath::TryAddU64(position, widthCount - 1U, lastPosition) &&
           TryNcdhwElementOffset(batchIndex, channelIndex, position, batch, channels, width,
                                 verifiedBatchStride, verifiedElementCount, offset) &&
           TryNcdhwElementOffset(batchIndex, lastChannel, lastPosition, batch, channels, width,
                                 verifiedBatchStride, verifiedElementCount, lastOffset) &&
           offset <= lastOffset;
}

CONV3D_POLYPHASE_CONTRACT_INLINE bool TrySignedWindow(
    uint64_t uStart, uint64_t leftHalo, uint64_t localWidth, int64_t& xStart, int64_t& xEnd)
{
    if (localWidth == 0U) {
        return false;
    }
    uint64_t unsignedEnd = 0U;
    if (!Conv3DDxSafeMath::TryAddU64(uStart, localWidth - 1U, unsignedEnd)) {
        return false;
    }

    if (uStart >= leftHalo) {
        const uint64_t value = uStart - leftHalo;
        if (value > kInt64Max) {
            return false;
        }
        xStart = static_cast<int64_t>(value);
    } else {
        const uint64_t value = leftHalo - uStart;
        if (value > kInt64Max) {
            return false;
        }
        xStart = -static_cast<int64_t>(value);
    }

    if (unsignedEnd >= leftHalo) {
        const uint64_t value = unsignedEnd - leftHalo;
        if (value > kInt64Max) {
            return false;
        }
        xEnd = static_cast<int64_t>(value);
    } else {
        const uint64_t value = leftHalo - unsignedEnd;
        if (value > kInt64Max) {
            return false;
        }
        xEnd = -static_cast<int64_t>(value);
    }
    return xEnd >= xStart;
}

struct WorkCoord {
    uint32_t batch = 0U;
    uint32_t n = 0U;
    uint32_t m = 0U;
};

CONV3D_POLYPHASE_CONTRACT_INLINE bool TryGetWorkItems(
    uint64_t batch, uint64_t nDim, uint64_t mDim, uint64_t& workItems)
{
    uint64_t perBatch = 0U;
    return batch != 0U && nDim != 0U && mDim != 0U &&
           Conv3DDxSafeMath::TryMulU64(nDim, mDim, perBatch) &&
           Conv3DDxSafeMath::TryMulU64(batch, perBatch, workItems) && workItems != 0U;
}

CONV3D_POLYPHASE_CONTRACT_INLINE bool TryDecodeWork(
    uint64_t task, uint64_t batch, uint64_t nDim, uint64_t mDim, WorkCoord& coord)
{
    uint64_t workItems = 0U;
    uint64_t perBatch = 0U;
    if (!TryGetWorkItems(batch, nDim, mDim, workItems) || task >= workItems ||
        !Conv3DDxSafeMath::TryMulU64(nDim, mDim, perBatch)) {
        return false;
    }
    const uint64_t batchIndex = task / perBatch;
    const uint64_t batchRemainder = task % perBatch;
    const uint64_t nIndex = batchRemainder / mDim;
    const uint64_t mIndex = batchRemainder % mDim;
    uint64_t encoded = 0U;
    uint64_t term = 0U;
    if (batchIndex >= batch || nIndex >= nDim || mIndex >= mDim ||
        !Conv3DDxSafeMath::TryMulU64(batchIndex, perBatch, encoded) ||
        !Conv3DDxSafeMath::TryMulU64(nIndex, mDim, term) ||
        !Conv3DDxSafeMath::TryAddU64(encoded, term, encoded) ||
        !Conv3DDxSafeMath::TryAddU64(encoded, mIndex, encoded) || encoded != task ||
        batchIndex > kUint32Max || nIndex > kUint32Max || mIndex > kUint32Max) {
        return false;
    }
    coord = WorkCoord{static_cast<uint32_t>(batchIndex), static_cast<uint32_t>(nIndex),
                      static_cast<uint32_t>(mIndex)};
    return true;
}

CONV3D_POLYPHASE_CONTRACT_INLINE bool TryGetRounds(
    uint64_t workItems, uint64_t coreNum, uint64_t coreIndex, uint64_t& rounds)
{
    if (workItems == 0U || coreNum == 0U || coreNum > workItems || coreIndex >= coreNum) {
        return false;
    }
    const uint64_t base = workItems / coreNum;
    const uint64_t tail = workItems % coreNum;
    return Conv3DDxSafeMath::TryAddU64(base, static_cast<uint64_t>(coreIndex < tail), rounds);
}

CONV3D_POLYPHASE_CONTRACT_INLINE bool TryGatherIndex(
    uint64_t lane, uint64_t stride, uint64_t m, uint64_t& index)
{
    uint64_t laneStride = 0U;
    return Conv3DDxSafeMath::TryMulU64(lane, stride, laneStride) &&
           Conv3DDxSafeMath::TryMulU64(laneStride, m, index);
}

CONV3D_POLYPHASE_CONTRACT_INLINE bool TryKSegmentTail(
    uint64_t kCompact, uint64_t baseK, uint64_t kSegment, uint64_t& tail)
{
    uint64_t completedSegments = 0U;
    return baseK != 0U && kSegment != 0U &&
           Conv3DDxSafeMath::TryMulU64(kSegment - 1U, baseK, completedSegments) &&
           Conv3DDxSafeMath::TrySubU64(kCompact, completedSegments, tail) && tail != 0U && tail <= baseK;
}

static constexpr uint64_t EncodeTilingKey(uint8_t loadB2, uint8_t kernelSplit, uint8_t groupMode,
                                          bool isBasic, uint8_t loadB1)
{
    return static_cast<uint64_t>(loadB2) | (static_cast<uint64_t>(kernelSplit) << 8U) |
           (static_cast<uint64_t>(groupMode) << 16U) |
           (static_cast<uint64_t>(isBasic ? 1U : 0U) << 24U) |
           (static_cast<uint64_t>(loadB1) << 25U);
}

constexpr uint64_t kDepthwiseTilingKey = 184549380ULL;
constexpr uint64_t kDenseBiasTilingKey = 218103812ULL;

static_assert(EncodeTilingKey(kLoadB2, kKernelSplit, kGroupMode, kIsBasic,
                              kDepthwiseLoadB1) == kDepthwiseTilingKey,
              "depthwise polyphase selector 与 tiling key 必须一致");
static_assert(EncodeTilingKey(kLoadB2, kKernelSplit, kGroupMode, kIsBasic,
                              kDenseBiasLoadB1) == kDenseBiasTilingKey,
              "dense bias polyphase selector 与 tiling key 必须一致");

#undef CONV3D_POLYPHASE_CONTRACT_INLINE

} // namespace Conv3DPolyphaseContract

#endif // CONV3D_DX_POLYPHASE_CONTRACT_H
