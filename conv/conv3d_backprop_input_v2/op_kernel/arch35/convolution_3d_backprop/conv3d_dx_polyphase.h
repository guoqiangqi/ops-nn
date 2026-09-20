/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Conv3DTransposeV2 polyphase 的 Host/Device 公共合同。
 */
#ifndef CONV3D_DX_POLYPHASE_H
#define CONV3D_DX_POLYPHASE_H

#include <cstdint>

#include "../conv3d_backprop_input_v2/conv3d_dx_safe_math.h"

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

#endif // CONV3D_DX_POLYPHASE_H

// Device definitions are requested by the kernel entry only. Host tiling
// includes this same file for the shared capacity and ABI contract.
#if defined(CONV3D_DX_POLYPHASE_KERNEL) && !defined(CONV3D_DX_POLYPHASE_KERNEL_IMPL_H)
#define CONV3D_DX_POLYPHASE_KERNEL_IMPL_H

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Conv3DTransposeV2 一维反卷积的 polyphase compact-K 专用模板。
 *
 * Polyphase 将步长转置卷积分成 s 个普通相位卷积。
 *
 * 数学分相
 *   s = strideW, q = Kw / s, J = Wo + q - 1
 *   k = r + s * t
 *
 *   F tap:  0   1   2   3   ...   s*q-1
 *           |   |   |   |
 *   phase0: 0 -------- s -------- 2s ...       F0[t] = F[s*t]
 *   phase1:     1 -------- 1+s ------- ...     F1[t] = F[1+s*t]
 *      ...
 *   phaseR:         r -------- r+s ----- ...   Fr[t] = F[r+s*t]
 *
 *   Y[b,n,s*u+r] = sum(t) X[b,n,u-t] * F[n,r+s*t]
 *
 * 相位结果与写回
 *   phase 0: P0[0] P0[1] ... P0[J-1] --+
 *   phase 1: P1[0] P1[1] ... P1[J-1] --+--> 交织
 *      ...                               |
 *   phase s-1                            |
 *
 *   Y: P0[0] P1[0] ... P{s-1}[0] P0[1] ... P{s-1}[J-1]
 *
 * 任务空间
 *   task = ((b * nDim) + nTile) * mDim + jTile
 *
 *       jTile  0        1                    mDim-1
 *   b,nTile  +--------+--------+ ... +----------------+
 *            | 唯一输出 [j0,j1)，覆盖 s 个相位       |
 *            +--------+--------+ ... +----------------+
 *
 *   jTile = task % mDim
 *   tmp   = task / mDim
 *   nTile = tmp % nDim
 *   b     = tmp / nDim
 *
 * 数据流与同步
 *
 *              B1 ready                       Output ready
 *   AIV1  ---------------->  AIC  ---------------------------->  AIV0
 *    |                       |                                    |
 *    | GM F                  | GM X[b]                            | wait READY
 *    v                       v                                    v
 *   UB raw -> 相位抽取/NZ -> L1 B1    L1 A1 -> L0A               UB FP32
 *                              |          |                       ^
 *                              +-> L0B -> MMAD FP32 -> L0C        |
 *                                               +-- AIC Fixpipe --+
 *    ^                       |                                    v
 *    |                       |                             相位交织/边界裁剪
 *    |                       |                                    |
 *    +-----------------------+  <---------------------------------+
 *            B1 free                       Output free          GM Y[b]
 *
 * 双 bank 协议
 *   seed : AIC  -> B1_FREE[0], B1_FREE[1]
 *          AIV0 -> OUT_FREE[0], OUT_FREE[1]
 *
 *   B1   : AIV1 wait FREE -> fill -> set READY
 *          AIC  wait READY -> consume -> set FREE
 *
 *   OUT  : AIC  wait FREE -> MMAD/Fixpipe L0C->AIV0 UB -> set READY
 *          AIV0 wait READY -> interleave/store -> set FREE
 *
 *   drain: AIV1 wait 最终 B1_FREE[0/1]
 *          AIC  wait 最终 OUT_FREE[0/1]
 *
 *   all-phase 的 B1 bank 一次承载 s 个 phase；one-phase 每次承载一个 phase。
 *   seed 只在工作组开始时执行，drain 在该组全部 batch/task 完成后执行。
 *
 *   X 批偏移 = b * Cx * Wo，Y 批偏移 = b * Cy * Wi。
 *   F 跨 batch 共享；每个任务独占输出，不使用原子写和跨核归约。
 * Dense-NZ + post-bias 数据线
 *
 *   GM Filter ND [Cx,Cy,Kw]
 *          | AIV1：按 phase/tap 直接 DN->NZ，不落 raw UB
 *          v
 *   L1 B1 [phase][tap][Cx/16][Cy/16][16][16]
 *          | AIC：tap 物理序递增，tap 内 channel 递增
 *   GM X -> L1 A1 -> L0A/L0B -> MMAD(FP32) -> L0C
 *                                               |
 *                                      Fixpipe NoQuant
 *                                               v
 *   GM Bias FP32 -> bank-local UB bias -----> UB phase FP32
 *                                               | AIV0：逐 N 广播加 bias
 *                                               v
 *                                       UB phase BF16
 *                                               | 交织/裁边
 *                                               v
 *                                           GM Y BF16
 *
 * branch1 沿用无 bias depthwise；branch4 只增加上述 Dense-NZ ingress 和
 * bank-local post-bias，不创建独立 MMAD/Fixpipe/跨核同步协议。
 */
#include "kernel_operator.h"
#include "op_common/op_kernel/math_util.h"
#include "op_common/op_kernel/platform_util.h"

namespace AscendC {

constexpr uint8_t POLYPHASE_SYNC_MODE = 4;
constexpr uint8_t POLYPHASE_FLAG_ID_MAX = 16;
constexpr uint8_t POLYPHASE_ALL_PHASE_B1 = Conv3DPolyphaseContract::kAllPhaseB1;
constexpr uint8_t POLYPHASE_ONE_PHASE_B1 = Conv3DPolyphaseContract::kOnePhaseB1;
constexpr uint8_t POLYPHASE_ABI_V2 = Conv3DPolyphaseContract::kAbiVersion;
constexpr uint8_t POLYPHASE_BRANCH_S2_PRESERVE = Conv3DPolyphaseContract::kBranchS2Preserve;
constexpr uint8_t POLYPHASE_BRANCH_DENSE_NZ = Conv3DPolyphaseContract::kBranchDenseNzIngress;
constexpr uint32_t POLYPHASE_C0 = 16;
constexpr uint32_t POLYPHASE_VECTOR_BF16 = Ops::Base::GetVRegSize() / sizeof(bfloat16_t);
constexpr uint32_t POLYPHASE_VECTOR_FP32 = Ops::Base::GetVRegSize() / sizeof(float);
constexpr uint32_t POLYPHASE_DATA_BLOCK_BYTES = Ops::Base::GetUbBlockSize();
constexpr NdDmaConfig POLYPHASE_NDDMA_CONFIG = {false};
constexpr FixpipeConfig POLYPHASE_COLUMN_MAJOR_UB = {CO2Layout::COLUMN_MAJOR, true};

struct PolyphaseWorkCoord {
    uint32_t batchIdx = 0;
    uint32_t nIdx = 0;
    uint32_t jIdx = 0;
};

struct PolyphaseWorkGeometry {
    uint32_t batchIdx = 0;
    uint32_t nStart = 0;
    uint32_t curN = 0;
    uint64_t uStart = 0;
    uint32_t curJ = 0;
    uint32_t jAlign = 0;
    uint32_t localA1W = 0;
    int64_t xStart = 0;
};

/**
 * raw ND=[N,Kcompact] -> B1 NZ=[Cout1,q,N1,C0,C0]。
 * raw 的 tap 按原核 r+s*t 递增存放；gather 使用 q-1-h，保证 B1 中 h
 * 对应原核 r+s*(q-1-h)，与 Load3D 递增窗口严格配对。
 */
__simd_vf__ inline void PolyphaseFilterDn2Nz(
    __ubuf__ uint16_t* index, __ubuf__ bfloat16_t* raw, __ubuf__ bfloat16_t* nz,
    uint16_t coutBlocks, uint16_t q, uint16_t kCompact)
{
    Reg::RegTensor<uint16_t> indexReg;
    Reg::RegTensor<bfloat16_t> valueReg;
    Reg::MaskReg fullMask = Reg::CreateMask<bfloat16_t, Reg::MaskPattern::ALL>();
    Reg::LoadAlign(indexReg, index);
    for (uint16_t coutBlock = 0; coutBlock < coutBlocks; ++coutBlock) {
        for (uint16_t h = 0; h < q; ++h) {
            const uint32_t srcBase = static_cast<uint32_t>(coutBlock) * POLYPHASE_C0 * q + (q - 1U - h);
            const uint32_t dstBase =
                (static_cast<uint32_t>(coutBlock) * q + h) * POLYPHASE_C0 * POLYPHASE_C0;
            Reg::Gather<bfloat16_t, bfloat16_t, uint16_t>(valueReg, raw + srcBase, indexReg, fullMask);
            Reg::StoreAlign(nz + dstBase, valueReg, fullMask);
            Reg::Gather<bfloat16_t, bfloat16_t, uint16_t>(
                valueReg, raw + srcBase + 8U * kCompact, indexReg, fullMask);
            Reg::StoreAlign(nz + dstBase + POLYPHASE_VECTOR_BF16, valueReg, fullMask);
        }
    }
}

namespace PolyphaseCompactK {

/**
 * 与注册工程 InterleaveKernelSplitNormal 相同的 s=2 Reg VF 热链。这里保留在
 * 新模板自己的 include 闭包中，避免把上游 helper 所依赖的 Intf/include 上下文
 * 注入旧 0x0B000002 翻译单元。
 */
template <class ReDstT>
__simd_vf__ inline void InterleaveKernelSplitNormal(
    __ubuf__ ReDstT* src0Ptr, __ubuf__ ReDstT* src1Ptr,
    __ubuf__ ReDstT* dst0Ptr, __ubuf__ ReDstT* dst1Ptr,
    uint32_t vfLen, uint32_t doubleVfLen, uint16_t repeatTimes)
{
    Reg::MaskReg preg = Reg::CreateMask<ReDstT, Reg::MaskPattern::ALL>();
    Reg::RegTensor<ReDstT> src0;
    Reg::RegTensor<ReDstT> src1;
    Reg::RegTensor<ReDstT> dst0;
    Reg::RegTensor<ReDstT> dst1;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        Reg::LoadAlign(src0, src0Ptr + i * vfLen);
        Reg::LoadAlign(src1, src1Ptr + i * vfLen);
        Reg::Interleave(dst0, dst1, src0, src1);
        Reg::StoreAlign(dst0Ptr + i * doubleVfLen, dst0, preg);
        Reg::StoreAlign(dst1Ptr + i * doubleVfLen, dst1, preg);
    }
}

} // namespace PolyphaseCompactK

/** s=3/4/5 的 phase-major -> 连续 W 变换。 */
template <uint32_t STRIDE>
__simd_vf__ inline void GatherPhaseMajorToW(
    __ubuf__ uint16_t* index, __ubuf__ bfloat16_t* src, __ubuf__ bfloat16_t* dst,
    uint16_t nAlign, uint16_t mAlign, uint16_t outputRowAlign)
{
    Reg::RegTensor<uint16_t> indexReg;
    Reg::RegTensor<bfloat16_t> valueReg;
    Reg::MaskReg fullMask = Reg::CreateMask<bfloat16_t, Reg::MaskPattern::ALL>();
    const uint16_t repeats = outputRowAlign / POLYPHASE_VECTOR_BF16;
    for (uint16_t n = 0; n < nAlign; ++n) {
        for (uint16_t repeat = 0; repeat < repeats; ++repeat) {
            const uint32_t vectorOffset = static_cast<uint32_t>(repeat) * POLYPHASE_VECTOR_BF16;
            Reg::LoadAlign(indexReg, index + vectorOffset);
            Reg::Gather<bfloat16_t, bfloat16_t, uint16_t>(
                valueReg, src + static_cast<uint32_t>(n) * mAlign, indexReg, fullMask);
            Reg::StoreAlign(
                dst + static_cast<uint32_t>(n) * outputRowAlign + vectorOffset, valueReg, fullMask);
        }
    }
}

constexpr Reg::CastTrait POLYPHASE_CAST_FP32_TO_BF16 = {
    Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT};

/** bank 内完成 FP32 bias 广播相加与 BF16 转换。 */
__simd_vf__ inline void PolyphaseAddBiasCast(
    __ubuf__ float* source, __ubuf__ float* bias, __ubuf__ bfloat16_t* destination,
    uint16_t stride, uint16_t nCount, uint16_t nPitch, uint16_t mAlign)
{
    Reg::RegTensor<float> sourceReg;
    Reg::RegTensor<float> biasReg;
    Reg::RegTensor<float> sumReg;
    Reg::RegTensor<bfloat16_t> outputReg;
    for (uint16_t phase = 0U; phase < stride; ++phase) {
        for (uint16_t n = 0U; n < nCount; ++n) {
            uint32_t remaining = mAlign;
            const uint32_t row = (static_cast<uint32_t>(phase) * nPitch + n) * mAlign;
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(biasReg, bias + n);
            for (uint32_t offset = 0U; offset < mAlign; offset += POLYPHASE_VECTOR_FP32) {
                Reg::MaskReg mask = Reg::UpdateMask<float>(remaining);
                Reg::LoadAlign(sourceReg, source + row + offset);
                Reg::Add(sumReg, sourceReg, biasReg, mask);
                Reg::Cast<bfloat16_t, float, POLYPHASE_CAST_FP32_TO_BF16>(outputReg, sumReg, mask);
                Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(
                    destination + row + offset, outputReg, mask);
            }
        }
    }
}

__simd_vf__ inline void PolyphaseCastNoBias(
    __ubuf__ float* source, __ubuf__ bfloat16_t* destination,
    uint16_t stride, uint16_t nCount, uint16_t nPitch, uint16_t mAlign)
{
    Reg::RegTensor<float> sourceReg;
    Reg::RegTensor<bfloat16_t> outputReg;
    for (uint16_t phase = 0U; phase < stride; ++phase) {
        for (uint16_t n = 0U; n < nCount; ++n) {
            uint32_t remaining = mAlign;
            const uint32_t row = (static_cast<uint32_t>(phase) * nPitch + n) * mAlign;
            for (uint32_t offset = 0U; offset < mAlign; offset += POLYPHASE_VECTOR_FP32) {
                Reg::MaskReg mask = Reg::UpdateMask<float>(remaining);
                Reg::LoadAlign(sourceReg, source + row + offset);
                Reg::Cast<bfloat16_t, float, POLYPHASE_CAST_FP32_TO_BF16>(outputReg, sourceReg, mask);
                Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(
                    destination + row + offset, outputReg, mask);
            }
        }
    }
}

class Conv3dDxOneDimWTilePolyphase {
public:
    using T = bfloat16_t;
    using L0cT = float;

    __aicore__ inline Conv3dDxOneDimWTilePolyphase() {}

    __aicore__ inline void Init(GM_ADDR filter, GM_ADDR dedy, GM_ADDR y,
                                const Conv3DBackpropInputArch35TilingData& tilingData,
                                GM_ADDR bias = nullptr, GM_ADDR workspace = nullptr)
    {
        tiling_ = &tilingData;
        const uint8_t flags = tilingData.reserved[Conv3DPolyphaseContract::kReservedFlagsIndex];
        initValid_ = Conv3DPolyphaseContract::IsSupportedLaunch(
            bias == nullptr, tilingData.reserved[Conv3DPolyphaseContract::kReservedAbiIndex],
            tilingData.reserved[Conv3DPolyphaseContract::kReservedBranchIndex],
            Conv3DPolyphaseContract::GetPostBias(flags), tilingData.isBiasFullLoad,
            Conv3DPolyphaseContract::GetLayoutVersion(flags),
            Conv3DPolyphaseContract::IsCoarseFilter(flags));
        if (!initValid_) {
            return;
        }
        filterGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(filter));
        dedyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dedy));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
        if (bias != nullptr) {
            biasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bias));
        }
        (void)workspace;
    }

    __aicore__ inline void Process()
    {
        if (!ValidateContract()) {
            return;
        }
        const uint64_t blockIdx = GetAicBlockIdx();
        if (blockIdx >= tiling_->coreNum) {
            return;
        }
        uint64_t workItems = 0U;
        uint64_t rounds = 0U;
        Conv3DPolyphaseContract::WorkCoord firstCoord;
        if (!Conv3DPolyphaseContract::TryGetWorkItems(tiling_->batch, tiling_->nDim, tiling_->mDim, workItems) ||
            !Conv3DPolyphaseContract::TryGetRounds(workItems, tiling_->coreNum, blockIdx, rounds) ||
            rounds == 0U ||
            !Conv3DPolyphaseContract::TryDecodeWork(
                blockIdx, tiling_->batch, tiling_->nDim, tiling_->mDim, firstCoord)) {
            return;
        }
        if ASCEND_IS_AIC_SCALAR {
            ProcessAic(blockIdx);
        }
        if ASCEND_IS_AIV_SCALAR {
            if (GetSubBlockIdx() == 0U) {
                ProcessAiv0(blockIdx);
            } else {
                ProcessAiv1(blockIdx);
            }
        }
    }

private:
    const Conv3DBackpropInputArch35TilingData* tiling_ = nullptr;
    GlobalTensor<T> filterGm_;
    GlobalTensor<T> dedyGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<float> biasGm_;
    Conv3DPolyphaseContract::PolyphaseGmAccessProof gmAccess_;
    Conv3DPolyphaseContract::PolyphaseMemoryLayout memoryLayout_;
    bool initValid_ = false;

    __aicore__ inline static uint32_t MinU32(uint32_t left, uint32_t right)
    {
        return left < right ? left : right;
    }

    __aicore__ inline uint32_t GetQ() const
    {
        return tiling_->stepKa;
    }

    __aicore__ inline uint32_t GetStride() const
    {
        return tiling_->stepKb;
    }

    __aicore__ inline uint32_t GetAlignedCout() const
    {
        return IsDenseNzIngress() ? tiling_->cout : POLYPHASE_C0;
    }

    __aicore__ inline bool IsDenseNzIngress() const
    {
        return tiling_->reserved[Conv3DPolyphaseContract::kReservedBranchIndex] ==
               POLYPHASE_BRANCH_DENSE_NZ;
    }

    __aicore__ inline bool IsCoarseFilterMode() const
    {
        return Conv3DPolyphaseContract::IsCoarseFilter(
            tiling_->reserved[Conv3DPolyphaseContract::kReservedFlagsIndex]);
    }

    __aicore__ inline uint32_t GetKCompact() const
    {
        return static_cast<uint32_t>(tiling_->kValueSegment);
    }

    __aicore__ inline uint32_t GetPhaseB1Elements() const
    {
        return IsCoarseFilterMode()
                   ? static_cast<uint32_t>(memoryLayout_.phaseB1Bytes / sizeof(T))
                   : tiling_->baseN * GetKCompact();
    }

    __aicore__ inline uint32_t GetA1Elements() const
    {
        return static_cast<uint32_t>(memoryLayout_.a1Bytes / sizeof(T));
    }

    __aicore__ inline uint32_t GetB1OffsetBytes() const
    {
        return static_cast<uint32_t>(memoryLayout_.b1OffsetBytes);
    }

    __aicore__ inline uint32_t GetB1BankElements() const
    {
        return static_cast<uint32_t>(memoryLayout_.b1BankBytes / sizeof(T));
    }

    __aicore__ inline uint64_t GetWorkItems() const
    {
        uint64_t workItems = 0U;
        return Conv3DPolyphaseContract::TryGetWorkItems(
                   tiling_->batch, tiling_->nDim, tiling_->mDim, workItems)
                   ? workItems
                   : 0U;
    }

    __aicore__ inline uint64_t GetRounds(uint64_t blockIdx) const
    {
        const uint64_t items = GetWorkItems();
        uint64_t rounds = 0U;
        return Conv3DPolyphaseContract::TryGetRounds(items, tiling_->coreNum, blockIdx, rounds)
                   ? rounds
                   : 0U;
    }

    __aicore__ inline bool DecodeWork(uint64_t basic, PolyphaseWorkCoord& coord) const
    {
        Conv3DPolyphaseContract::WorkCoord decoded;
        if (!Conv3DPolyphaseContract::TryDecodeWork(
                basic, tiling_->batch, tiling_->nDim, tiling_->mDim, decoded)) {
            return false;
        }
        coord.batchIdx = decoded.batch;
        coord.nIdx = decoded.n;
        coord.jIdx = decoded.m;
        return true;
    }

    __aicore__ inline void DeriveGeometry(const PolyphaseWorkCoord& coord,
                                          PolyphaseWorkGeometry& geometry) const
    {
        geometry.batchIdx = coord.batchIdx;
        geometry.nStart = coord.nIdx * tiling_->baseN;
        geometry.curN = MinU32(tiling_->baseN, tiling_->cin - geometry.nStart);
        geometry.uStart = static_cast<uint64_t>(coord.jIdx) * tiling_->singleCoreM;
        const uint64_t j = static_cast<uint64_t>(tiling_->wo) + GetQ() - 1U;
        geometry.curJ = MinU32(
            static_cast<uint32_t>(tiling_->singleCoreM), static_cast<uint32_t>(j - geometry.uStart));
        geometry.jAlign = Ops::Base::CeilAlign<uint32_t>(geometry.curJ, POLYPHASE_C0);
        geometry.localA1W = geometry.jAlign + GetQ() - 1U;
        int64_t xEnd = 0;
        (void)Conv3DPolyphaseContract::TrySignedWindow(
            geometry.uStart, GetQ() - 1U, geometry.localA1W, geometry.xStart, xEnd);
    }

    __aicore__ inline void DeriveInnerGeometry(const PolyphaseWorkGeometry& bundle, uint32_t inner,
                                               PolyphaseWorkGeometry& tile) const
    {
        tile.batchIdx = bundle.batchIdx;
        tile.nStart = bundle.nStart;
        tile.curN = bundle.curN;
        tile.uStart = bundle.uStart + inner;
        tile.curJ = MinU32(tiling_->baseM, bundle.curJ - inner);
        tile.jAlign = Ops::Base::CeilAlign<uint32_t>(tile.curJ, POLYPHASE_C0);
        // 尾块仍使用固定 baseM pitch。
        tile.localA1W = tiling_->baseM + GetQ() - 1U;
        int64_t xEnd = 0;
        (void)Conv3DPolyphaseContract::TrySignedWindow(
            tile.uStart, GetQ() - 1U, tile.localA1W, tile.xStart, xEnd);
    }

    __aicore__ inline bool ValidateContract()
    {
        // Host tiling owns shape admission and tile geometry. The kernel only needs
        // the launch ABI, address proof and local-memory layout used below.
        if (!initValid_ || tiling_->baseM == 0U || tiling_->baseK == 0U ||
            tiling_->coreNum == 0U || GetQ() == 0U || GetStride() == 0U) {
            return false;
        }
        const bool dense = IsDenseNzIngress();
        if (!Conv3DPolyphaseContract::TryProvePolyphaseGmAccess(
                tiling_->batch, tiling_->cout, tiling_->cin, tiling_->group,
                tiling_->wo, tiling_->wi, tiling_->wk, sizeof(T), sizeof(T),
                sizeof(T), dense, sizeof(float), gmAccess_)) {
            return false;
        }

        Conv3DPolyphaseContract::PolyphaseCapacitySnapshot capacity;
        capacity.l1Bytes = TOTAL_L1_SIZE;
        capacity.l0ABytes = TOTAL_L0A_SIZE;
        capacity.l0BBytes = TOTAL_L0B_SIZE;
        capacity.l0CBytes = TOTAL_L0C_SIZE;
        capacity.ubBytes = TOTAL_UB_SIZE;
        capacity.dataBlockBytes = POLYPHASE_DATA_BLOCK_BYTES;
        capacity.vectorRegBytes = Ops::Base::GetVRegSize();
        bool layoutOk = false;
        if (IsCoarseFilterMode()) {
            Conv3DPolyphaseContract::CoarseFilterLayoutInput input;
            input.branch = tiling_->reserved[Conv3DPolyphaseContract::kReservedBranchIndex];
            input.stride = GetStride();
            input.q = GetQ();
            input.kernelWidth = tiling_->wk;
            input.xChannels = tiling_->cout;
            input.yChannels = tiling_->cin;
            input.baseM = tiling_->baseM;
            input.baseK = tiling_->baseK;
            input.singleCoreM = tiling_->singleCoreM;
            input.mDim = tiling_->mDim;
            input.residencyMode = tiling_->enableFullLoad;
            layoutOk = Conv3DPolyphaseContract::TryDeriveCoarseFilterLayout(input, capacity, memoryLayout_);
        } else {
            Conv3DPolyphaseContract::PolyphaseLayoutInput input;
            input.branch = tiling_->reserved[Conv3DPolyphaseContract::kReservedBranchIndex];
            input.stride = GetStride();
            input.q = GetQ();
            input.xChannels = tiling_->cout;
            input.baseM = tiling_->baseM;
            input.baseK = tiling_->baseK;
            input.singleCoreM = tiling_->singleCoreM;
            input.residencyMode = tiling_->enableFullLoad;
            layoutOk = Conv3DPolyphaseContract::TryDeriveMemoryLayout(input, capacity, memoryLayout_);
        }
        return layoutOk && memoryLayout_.a1Bytes <= Conv3DPolyphaseContract::kUint32Max &&
               memoryLayout_.b1OffsetBytes <= Conv3DPolyphaseContract::kUint32Max &&
               memoryLayout_.b1BankBytes <= Conv3DPolyphaseContract::kUint32Max &&
               memoryLayout_.outputBankPitchBytes <= Conv3DPolyphaseContract::kUint32Max;
    }

    __aicore__ inline void ComputePhaseTileToUb(const PolyphaseWorkGeometry& geometry, uint32_t innerStart,
                                                uint32_t curM, uint32_t mAlign, uint32_t outputStride,
                                                uint32_t outputBank, uint32_t phase, uint32_t outputInnerOffset,
                                                LocalTensor<T>& a1, LocalTensor<T>& b1) const
    {
        const uint32_t slotElements = tiling_->baseN * mAlign;
        const uint32_t bankBytes = GetOutputBankBytes(mAlign);
        if (IsDenseNzIngress()) {
            const uint32_t offsetBytes = outputBank * bankBytes +
                static_cast<uint32_t>(memoryLayout_.sourceOffsetBytes) +
                (phase * slotElements + outputInnerOffset) * sizeof(float);
            LocalTensor<float> phaseOut(TPosition::VECIN, offsetBytes, slotElements);
            ComputeDensePhaseTile(geometry, innerStart, curM, outputStride, a1, b1, phaseOut);
            return;
        }
        const uint32_t phaseBytes = slotElements * sizeof(T);
        const uint32_t offsetBytes = outputBank * bankBytes + phase * phaseBytes +
                                     outputInnerOffset * sizeof(T);
        LocalTensor<T> phaseOut(TPosition::VECIN, offsetBytes, slotElements);
        ComputePhaseTile(geometry, innerStart, curM, outputStride, a1, b1, phaseOut);
    }

    __aicore__ inline void SeedAicProtocol() const
    {
        // B-free: AIC flag 16+b 映射到 AIV1 flag b。
        CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_FLAG_ID_MAX);
        CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_FLAG_ID_MAX + 1U);
    }

    __aicore__ inline void DrainAicProtocol() const
    {
        // 等待 AIV0 对两个输出 bank 的最终释放。
        CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(0);
        CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(1);
    }

    __aicore__ inline void ProcessAicAllPhase(uint64_t blockIdx) const
    {
        const uint64_t rounds = GetRounds(blockIdx);
        uint64_t basic = blockIdx;
        uint32_t outputOrdinal = 0;
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
        SeedAicProtocol();
        for (uint64_t round = 0; round < rounds; ++round, basic += tiling_->coreNum) {
            PolyphaseWorkCoord coord;
            PolyphaseWorkGeometry geometry;
            if (!DecodeWork(basic, coord)) {
                return;
            }
            DeriveGeometry(coord, geometry);
            const uint32_t workBank = static_cast<uint32_t>(round & 1U);
            WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
            LocalTensor<T> a1(TPosition::A1, 0, GetA1Elements());
            LoadA1(geometry, a1);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
            CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_FLAG_ID_MAX + workBank);
            for (uint32_t inner = 0; inner < geometry.curJ; inner += tiling_->baseM) {
                const uint32_t curM = MinU32(tiling_->baseM, geometry.curJ - inner);
                const uint32_t outputBank = outputOrdinal & 1U;
                CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(outputBank);
                for (uint32_t phase = 0; phase < GetStride(); ++phase) {
                    const uint32_t bOffset = GetB1OffsetBytes() +
                        (workBank * GetB1BankElements() + phase * GetPhaseB1Elements()) * sizeof(T);
                    LocalTensor<T> b1(TPosition::B1, bOffset, GetPhaseB1Elements());
                    ComputePhaseTileToUb(geometry, inner, curM,
                                         Ops::Base::CeilAlign<uint32_t>(tiling_->baseM, POLYPHASE_C0),
                                         Ops::Base::CeilAlign<uint32_t>(tiling_->baseM, POLYPHASE_C0),
                                         outputBank, phase, 0U,
                                         a1, b1);
                }
                CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(outputBank);
                ++outputOrdinal;
            }
            CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_FLAG_ID_MAX + workBank);
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        }
        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
        DrainAicProtocol();
    }

    __aicore__ inline void ProcessAicOnePhase(uint64_t blockIdx) const
    {
        const uint64_t rounds = GetRounds(blockIdx);
        uint64_t basic = blockIdx;
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
        SeedAicProtocol();
        for (uint64_t round = 0; round < rounds; ++round, basic += tiling_->coreNum) {
            PolyphaseWorkCoord coord;
            PolyphaseWorkGeometry geometry;
            if (!DecodeWork(basic, coord)) {
                return;
            }
            DeriveGeometry(coord, geometry);
            const uint32_t outputBank = static_cast<uint32_t>(round & 1U);
            const uint32_t stripeAlign =
                Ops::Base::CeilAlign<uint32_t>(static_cast<uint32_t>(tiling_->singleCoreM), POLYPHASE_C0);
            WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
            LocalTensor<T> a1(TPosition::A1, 0, GetA1Elements());
            LoadA1(geometry, a1);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
            CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(outputBank);
            uint32_t phaseOrdinal = static_cast<uint32_t>(round * GetStride());
            for (uint32_t phase = 0; phase < GetStride(); ++phase, ++phaseOrdinal) {
                const uint32_t bBank = phaseOrdinal & 1U;
                CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_FLAG_ID_MAX + bBank);
                const uint32_t bOffset = GetB1OffsetBytes() + bBank * GetB1BankElements() * sizeof(T);
                LocalTensor<T> b1(TPosition::B1, bOffset, GetPhaseB1Elements());
                for (uint32_t inner = 0; inner < geometry.curJ; inner += tiling_->baseM) {
                    const uint32_t curM = MinU32(tiling_->baseM, geometry.curJ - inner);
                    ComputePhaseTileToUb(geometry, inner, curM, stripeAlign, stripeAlign, outputBank, phase, inner,
                                         a1, b1);
                }
                CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_FLAG_ID_MAX + bBank);
            }
            CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(outputBank);
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        }
        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
        DrainAicProtocol();
    }

    __aicore__ inline void ProcessAic(uint64_t blockIdx) const
    {
        if (IsCoarseFilterMode()) {
            ProcessAicCoarse(blockIdx);
            return;
        }
        if (tiling_->enableFullLoad == POLYPHASE_ALL_PHASE_B1) {
            ProcessAicAllPhase(blockIdx);
        } else {
            ProcessAicOnePhase(blockIdx);
        }
    }

    __aicore__ inline void ProcessAiv1(uint64_t blockIdx) const
    {
        if (IsCoarseFilterMode()) {
            return;
        }
        const uint64_t rounds = GetRounds(blockIdx);
        uint64_t basic = blockIdx;
        if (!IsDenseNzIngress()) {
            LocalTensor<uint16_t> index(TPosition::VECIN, 2U * GetPhaseB1Elements() * sizeof(T),
                                        POLYPHASE_VECTOR_BF16);
            SetFilterGatherIndex(index);
        }
        NdDmaDci();
        uint32_t phaseOrdinal = 0;
        for (uint64_t round = 0; round < rounds; ++round, basic += tiling_->coreNum) {
            PolyphaseWorkCoord coord;
            PolyphaseWorkGeometry geometry;
            if (!DecodeWork(basic, coord)) {
                return;
            }
            DeriveGeometry(coord, geometry);
            if (tiling_->enableFullLoad == POLYPHASE_ALL_PHASE_B1) {
                const uint32_t bank = static_cast<uint32_t>(round & 1U);
                CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
                for (uint32_t phase = 0; phase < GetStride(); ++phase) {
                    const uint32_t bOffset = GetB1OffsetBytes() +
                        (bank * GetB1BankElements() + phase * GetPhaseB1Elements()) * sizeof(T);
                    if (IsDenseNzIngress()) {
                        PackDenseFilterPhaseDirectNz(geometry, phase, bOffset);
                    } else {
                        PackFilterPhase(geometry, phase, bOffset);
                    }
                }
                CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
            } else {
                for (uint32_t phase = 0; phase < GetStride(); ++phase, ++phaseOrdinal) {
                    const uint32_t bank = phaseOrdinal & 1U;
                    CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
                    const uint32_t bOffset = GetB1OffsetBytes() + bank * GetB1BankElements() * sizeof(T);
                    if (IsDenseNzIngress()) {
                        PackDenseFilterPhaseDirectNz(geometry, phase, bOffset);
                    } else {
                        PackFilterPhase(geometry, phase, bOffset);
                    }
                    CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
                }
            }
        }
        // 两个 bank 都必须由 AIC 最终消费后才允许 kernel 退出。
        CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(0);
        CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(1);
    }

    __aicore__ inline void SeedAiv0Protocol() const
    {
        CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(0);
        CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(1);
    }

    __aicore__ inline void ProcessAiv0(uint64_t blockIdx) const
    {
        const uint64_t rounds = GetRounds(blockIdx);
        uint64_t basic = blockIdx;
        uint32_t outputOrdinal = 0;
        SeedAiv0Protocol();
        for (uint64_t round = 0; round < rounds; ++round, basic += tiling_->coreNum) {
            PolyphaseWorkCoord coord;
            PolyphaseWorkGeometry geometry;
            if (!DecodeWork(basic, coord)) {
                return;
            }
            DeriveGeometry(coord, geometry);
            if (tiling_->enableFullLoad == POLYPHASE_ALL_PHASE_B1) {
                const uint32_t mAlign = Ops::Base::CeilAlign<uint32_t>(tiling_->baseM, POLYPHASE_C0);
                bool biasReady[2] = {false, false};
                for (uint32_t inner = 0; inner < geometry.curJ; inner += tiling_->baseM) {
                    const uint32_t curM = MinU32(tiling_->baseM, geometry.curJ - inner);
                    const uint32_t bank = outputOrdinal & 1U;
                    CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_V>(bank);
                    TransformAndStore(geometry, inner, curM, mAlign, bank, !biasReady[bank]);
                    biasReady[bank] = true;
                    CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
                    ++outputOrdinal;
                }
            } else {
                const uint32_t bank = IsCoarseFilterMode() ? 0U :
                    static_cast<uint32_t>(round & 1U);
                if (IsCoarseFilterMode()) {
                    const uint32_t mAlign = tiling_->baseM;
                    for (uint32_t inner = 0U; inner < geometry.curJ; inner += tiling_->baseM) {
                        PolyphaseWorkGeometry tile;
                        DeriveInnerGeometry(geometry, inner, tile);
                        CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_V>(bank);
                        TransformAndStore(tile, 0, tile.curJ, mAlign, bank, true);
                        if (tiling_->singleCoreM != tiling_->baseM || round + 1U < rounds) {
                            PipeBarrier<PIPE_ALL>();
                        }
                        CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
                    }
                } else {
                    const uint32_t mAlign = Ops::Base::CeilAlign<uint32_t>(
                        static_cast<uint32_t>(tiling_->singleCoreM), POLYPHASE_C0);
                    CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_V>(bank);
                    TransformAndStore(geometry, 0, geometry.curJ, mAlign, bank,
                                      IsDenseNzIngress());
                    CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
                }
            }
        }
        // AIC drain 会消费最终两次 free，此处无需额外全核屏障。
    }
    // Scenario-specific computation and scheduling stay with the DX kernel.
    // depthwise computation
    __aicore__ inline void ComputePhaseTile(const PolyphaseWorkGeometry& geometry, uint32_t innerStart,
                                            uint32_t curM, uint32_t outputStride, LocalTensor<T>& a1, LocalTensor<T>& b1,
                                            LocalTensor<T>& phaseOut) const
    {
        const uint32_t mAlign = Ops::Base::CeilAlign<uint32_t>(curM, POLYPHASE_C0);
        LocalTensor<L0cT> c0(TPosition::CO1, 0, tiling_->baseM * tiling_->baseN);
        const uint32_t a2BankElements = tiling_->baseM * tiling_->baseK;
        const uint32_t b2BankElements = tiling_->baseN * tiling_->baseK;
        // 单 bank 连续覆写会让后一 K 步与前一 MMAD 的 L0A 消费形成硬件风险。
        // 与官方 small-kernel 一致，A2/B2 使用双缓冲并为每个 bank 保留独立事件。
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
        bool firstK = true;
        uint32_t kOrdinal = 0;
        for (uint32_t kOffset = 0; kOffset < GetKCompact(); kOffset += tiling_->baseK, ++kOrdinal) {
            const uint32_t curK = MinU32(tiling_->baseK, GetKCompact() - kOffset);
            const uint32_t bank = kOrdinal & 1U;
            const event_t event = static_cast<event_t>(bank);
            LocalTensor<T> a2(TPosition::A2, bank * a2BankElements * sizeof(T), a2BankElements);
            LocalTensor<T> b2(TPosition::B2, bank * b2BankElements * sizeof(T), b2BankElements);
            WaitFlag<HardEvent::M_MTE1>(event);
            LoadA1ToA2(geometry, innerStart, mAlign, kOffset, curK, a1, a2);
            LoadB1ToB2(kOffset, curK, geometry.curN, b1, b2);
            SetFlag<HardEvent::MTE1_M>(event);
            WaitFlag<HardEvent::MTE1_M>(event);
            MmadParams mm;
            mm.m = static_cast<uint16_t>(mAlign);
            mm.n = static_cast<uint16_t>(
                Ops::Base::CeilDiv<uint64_t>(geometry.curN, POLYPHASE_C0) * POLYPHASE_C0);
            mm.k = static_cast<uint16_t>(curK);
            mm.cmatrixInitVal = firstK;
            mm.cmatrixSource = false;
            mm.isBias = false;
            Mmad(c0, a2, b2, mm);
            // 必须等待本次 MMAD 完整消费 L0A/L0B 后再置 M_MTE1；否则第三个 K
            // 段复用双缓冲 bank 时会覆盖仍在读取的数据，表现为非确定性分相位误差。
            PipeBarrier<PIPE_M>();
            firstK = false;
            SetFlag<HardEvent::M_MTE1>(event);
        }
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        SetFlag<HardEvent::M_FIX>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_FIX>(static_cast<event_t>(0));

        FixpipeParamsArch3510<CO2Layout::COLUMN_MAJOR> fix;
        fix.params.dnNum = 1;
        fix.params.srcNzMatrixStride = 0;
        fix.params.dstDnMatrixStride = 0;
        fix.params.srcNzC0Stride = 1;
        fix.mSize = static_cast<uint16_t>(mAlign);
        fix.nSize = static_cast<uint16_t>(POLYPHASE_C0);
        fix.srcStride = static_cast<uint16_t>(mAlign);
        fix.dstStride = static_cast<uint16_t>(outputStride);
        fix.quantPre = QuantMode_t::F322BF16;
        Fixpipe<T, L0cT, POLYPHASE_COLUMN_MAJOR_UB>(phaseOut, c0, fix);
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
    }

    // dense computation
    __aicore__ inline void ComputeDensePhaseTile(
        const PolyphaseWorkGeometry& geometry, uint32_t innerStart, uint32_t curM,
        uint32_t outputStride, LocalTensor<T>& a1, LocalTensor<T>& b1,
        LocalTensor<float>& phaseOut) const
    {
        const uint32_t mAlign = Ops::Base::CeilAlign<uint32_t>(curM, POLYPHASE_C0);
        const uint32_t channelTile = static_cast<uint32_t>(memoryLayout_.channelTile);
        const uint32_t a2BankElements = tiling_->baseM * channelTile;
        const uint32_t b2BankElements = tiling_->baseN * channelTile;
        LocalTensor<L0cT> c0(TPosition::CO1, 0, tiling_->baseM * tiling_->baseN);
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
        bool firstK = true;
        uint32_t ordinal = 0U;
        // B1 的 tap 轴逆序，倒序读取即可保持物理 tap 的升序累加。
        for (uint32_t tapDown = GetQ(); tapDown > 0U; --tapDown) {
            const uint32_t tap = tapDown - 1U;
            for (uint32_t channel = 0U; channel < GetAlignedCout();
                 channel += channelTile, ++ordinal) {
                const uint32_t curK = MinU32(channelTile, GetAlignedCout() - channel);
                const uint32_t bank = ordinal & 1U;
                const event_t event = static_cast<event_t>(bank);
                LocalTensor<T> a2(TPosition::A2, bank * a2BankElements * sizeof(T), a2BankElements);
                LocalTensor<T> b2(TPosition::B2, bank * b2BankElements * sizeof(T), b2BankElements);
                WaitFlag<HardEvent::M_MTE1>(event);
                LoadA1ToA2Tap(geometry, innerStart, mAlign, channel, curK, tap, a1, a2);
                LoadB1ToB2Tap(channel, curK, geometry.curN, tap, b1, b2);
                SetFlag<HardEvent::MTE1_M>(event);
                WaitFlag<HardEvent::MTE1_M>(event);
                MmadParams mm;
                mm.m = static_cast<uint16_t>(mAlign);
                mm.n = static_cast<uint16_t>(POLYPHASE_C0);
                mm.k = static_cast<uint16_t>(curK);
                mm.cmatrixInitVal = firstK;
                mm.cmatrixSource = false;
                mm.isBias = false;
                Mmad(c0, a2, b2, mm);
                PipeBarrier<PIPE_M>();
                firstK = false;
                SetFlag<HardEvent::M_MTE1>(event);
            }
        }
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        SetFlag<HardEvent::M_FIX>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_FIX>(static_cast<event_t>(0));
        FixpipeParamsArch3510<CO2Layout::COLUMN_MAJOR> fix;
        fix.params.dnNum = 1;
        fix.params.srcNzMatrixStride = 0;
        fix.params.dstDnMatrixStride = 0;
        fix.params.srcNzC0Stride = 1;
        fix.mSize = static_cast<uint16_t>(mAlign);
        fix.nSize = static_cast<uint16_t>(POLYPHASE_C0);
        fix.srcStride = static_cast<uint16_t>(mAlign);
        fix.dstStride = static_cast<uint16_t>(outputStride);
        fix.quantPre = QuantMode_t::NoQuant;
        Fixpipe<float, L0cT, POLYPHASE_COLUMN_MAJOR_UB>(phaseOut, c0, fix);
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
    }

    // coarse computation
    __aicore__ inline void ProcessAicCoarse(uint64_t blockIdx) const
    {
        const uint64_t rounds = GetRounds(blockIdx);
        uint64_t basic = blockIdx;
        const uint32_t channelTile = static_cast<uint32_t>(memoryLayout_.channelTile);
        const uint32_t a2BankElements =
            static_cast<uint32_t>(memoryLayout_.a2BankBytes / sizeof(T));
        const uint32_t b2BankElements =
            static_cast<uint32_t>(memoryLayout_.b2BankBytes / sizeof(T));
        const uint32_t phaseCBytes = static_cast<uint32_t>(
            memoryLayout_.l0CNeedBytes / GetStride());
        const uint32_t phaseCElements = phaseCBytes / sizeof(L0cT);
        const uint32_t slotElements = tiling_->baseN * tiling_->baseM;

        SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(1));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        LocalTensor<T> a1(TPosition::A1, 0U, GetA1Elements());
        uint32_t cachedBatch = tiling_->batch;
        for (uint64_t round = 0U; round < rounds;
             ++round, basic += tiling_->coreNum) {
            PolyphaseWorkCoord coord;
            PolyphaseWorkGeometry bundle;
            if (!DecodeWork(basic, coord)) {
                return;
            }
            DeriveGeometry(coord, bundle);
            for (uint32_t inner = 0U; inner < bundle.curJ; inner += tiling_->baseM) {
            PolyphaseWorkGeometry geometry;
            DeriveInnerGeometry(bundle, inner, geometry);
            const uint32_t outputBank = 0U;

            // Reuse A1 only when every task on a core has the same width window.
            if (tiling_->mDim != 1U ||
                tiling_->singleCoreM != tiling_->baseM ||
                coord.batchIdx != cachedBatch) {
                LoadA1(geometry, a1);
                cachedBatch = coord.batchIdx;
            }
            CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(outputBank);

            uint32_t operationOrdinal = 0U;
            uint32_t chunkOrdinal = 0U;
            // Prime bank 0. After each bank becomes readable by MTE1,
            // issue the next GM->B1 transfer into the other bank before
            // consuming this bank in the tap loop.
            WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
            LocalTensor<T> firstB1(
                TPosition::B1, GetB1OffsetBytes(),
                GetB1BankElements());
            LoadCoarseFilterChunk(
                geometry, 0U, MinU32(channelTile, tiling_->cout),
                firstB1);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
            for (uint32_t channelStart = 0U; channelStart < tiling_->cout;
                 channelStart += channelTile, ++chunkOrdinal) {
                const uint32_t curChannel =
                    MinU32(channelTile, tiling_->cout - channelStart);
                const uint32_t b1Bank = chunkOrdinal & 1U;
                const event_t b1Event = static_cast<event_t>(b1Bank);
                LocalTensor<T> b1(
                    TPosition::B1,
                    GetB1OffsetBytes() + b1Bank * GetB1BankElements() * sizeof(T),
                    GetB1BankElements());
                WaitFlag<HardEvent::MTE2_MTE1>(b1Event);
                const uint32_t nextStart = channelStart + curChannel;
                if (nextStart < tiling_->cout) {
                    const uint32_t nextBank = b1Bank ^ 1U;
                    const event_t nextEvent = static_cast<event_t>(nextBank);
                    WaitFlag<HardEvent::MTE1_MTE2>(nextEvent);
                    LocalTensor<T> nextB1(
                        TPosition::B1,
                        GetB1OffsetBytes() +
                            nextBank * GetB1BankElements() * sizeof(T),
                        GetB1BankElements());
                    LoadCoarseFilterChunk(
                        geometry, nextStart,
                        MinU32(channelTile, tiling_->cout - nextStart),
                        nextB1);
                    SetFlag<HardEvent::MTE2_MTE1>(nextEvent);
                }

                for (uint32_t phase = 0U; phase < GetStride(); ++phase) {
                    LocalTensor<L0cT> c0(
                        TPosition::CO1, phase * phaseCBytes, phaseCElements);
                    for (uint32_t logicalTap = 0U; logicalTap < GetQ();
                         ++logicalTap, ++operationOrdinal) {
                        const uint32_t originalTap =
                            phase + GetStride() * (GetQ() - 1U - logicalTap);
                        const uint32_t l0Bank = 0U;
                        const event_t l0Event = static_cast<event_t>(l0Bank);
                        LocalTensor<T> a2(
                            TPosition::A2,
                            l0Bank * memoryLayout_.a2BankBytes, a2BankElements);
                        LocalTensor<T> b2(
                            TPosition::B2,
                            l0Bank * memoryLayout_.b2BankBytes, b2BankElements);
                        WaitFlag<HardEvent::M_MTE1>(l0Event);
                        LoadA1ToA2Tap(
                            geometry, 0U, tiling_->baseM, channelStart,
                            curChannel, logicalTap, a1, a2);
                        LoadCoarseB1ToB2Tap(
                            curChannel, geometry.curN, originalTap, b1, b2);
                        SetFlag<HardEvent::MTE1_M>(l0Event);
                        WaitFlag<HardEvent::MTE1_M>(l0Event);
                        MmadParams mm;
                        mm.m = static_cast<uint16_t>(tiling_->baseM);
                        mm.n = static_cast<uint16_t>(geometry.curN);
                        mm.k = static_cast<uint16_t>(curChannel);
                        mm.cmatrixInitVal =
                            channelStart == 0U && logicalTap == 0U;
                        mm.cmatrixSource = false;
                        mm.isBias = false;
                        Mmad(c0, a2, b2, mm);
                        PipeBarrier<PIPE_M>();
                        SetFlag<HardEvent::M_MTE1>(l0Event);
                    }
                }
                SetFlag<HardEvent::MTE1_MTE2>(b1Event);
            }

            WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
            WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
            SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
            SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
            SetFlag<HardEvent::M_FIX>(static_cast<event_t>(0));
            WaitFlag<HardEvent::M_FIX>(static_cast<event_t>(0));
            for (uint32_t phase = 0U; phase < GetStride(); ++phase) {
                const uint32_t outputOffset = outputBank *
                    static_cast<uint32_t>(memoryLayout_.outputBankPitchBytes) +
                    static_cast<uint32_t>(memoryLayout_.sourceOffsetBytes) +
                    phase * slotElements * sizeof(float);
                LocalTensor<float> phaseOut(
                    TPosition::VECIN, outputOffset, slotElements);
                LocalTensor<L0cT> c0(
                    TPosition::CO1, phase * phaseCBytes, phaseCElements);
                FixpipeParamsArch3510<CO2Layout::COLUMN_MAJOR> fix;
                fix.params.dnNum = 1;
                fix.params.srcNzMatrixStride = 0;
                fix.params.dstDnMatrixStride = 0;
                fix.params.srcNzC0Stride = 1;
                fix.mSize = static_cast<uint16_t>(tiling_->baseM);
                fix.nSize = static_cast<uint16_t>(geometry.curN);
                fix.srcStride = static_cast<uint16_t>(tiling_->baseM);
                fix.dstStride = static_cast<uint16_t>(tiling_->baseM);
                fix.quantPre = QuantMode_t::NoQuant;
                Fixpipe<float, L0cT, POLYPHASE_COLUMN_MAJOR_UB>(
                    phaseOut, c0, fix);
            }
            SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
            WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
            if (tiling_->singleCoreM != tiling_->baseM || round + 1U < rounds) {
                PipeBarrier<PIPE_ALL>();
            }
            CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(outputBank);
            }
        }
        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(1));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        DrainAicProtocol();
    }
    // Data ingress, format conversion and output movement.
#include "conv3d_dx_polyphase_func.h"
};

} // namespace AscendC

#endif // CONV3D_DX_POLYPHASE_KERNEL_IMPL_H
