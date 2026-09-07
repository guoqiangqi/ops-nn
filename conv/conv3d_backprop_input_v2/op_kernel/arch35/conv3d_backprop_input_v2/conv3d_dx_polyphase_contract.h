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
#define CONV3D_DX_POLYPHASE_LOAD_B1 5

namespace Conv3DPolyphaseContract {

#if defined(__CCE_AICORE__)
#define CONV3D_POLYPHASE_CONTRACT_INLINE __aicore__ inline
#else
#define CONV3D_POLYPHASE_CONTRACT_INLINE inline
#endif

constexpr uint8_t kAbiVersion = 2U;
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
constexpr uint8_t kL0CSingleBuffer = 1U;
constexpr uint8_t kL1SingleBuffer = 1U;

constexpr uint8_t kLoadB2 = CONV3D_DX_POLYPHASE_LOAD_B2;
constexpr uint8_t kKernelSplit = CONV3D_DX_POLYPHASE_KERNEL_SPLIT;
constexpr uint8_t kGroupMode = CONV3D_DX_POLYPHASE_GROUP_MODE;
constexpr bool kIsBasic = CONV3D_DX_POLYPHASE_IS_BASIC != 0;
constexpr uint8_t kLoadB1 = CONV3D_DX_POLYPHASE_LOAD_B1;

constexpr uint32_t kReservedCount = 8U;
constexpr uint32_t kReservedAbiIndex = 0U;
constexpr uint32_t kReservedBranchIndex = 1U;
constexpr uint32_t kReservedB1PbufferIndex = 2U;
constexpr uint32_t kReservedPostBiasIndex = 3U;

static constexpr bool IsSelectorTuple(uint8_t loadB2, uint8_t kernelSplit, uint8_t groupMode,
                                      bool isBasic, uint8_t loadB1)
{
    return loadB2 == kLoadB2 && kernelSplit == kKernelSplit &&
           groupMode == kGroupMode && isBasic == kIsBasic && loadB1 == kLoadB1;
}

static constexpr bool IsNoUserWorkspaceSelector(uint8_t loadB2, uint8_t kernelSplit, uint8_t groupMode,
                                                bool isBasic, uint8_t loadB1)
{
    return IsSelectorTuple(loadB2, kernelSplit, groupMode, isBasic, loadB1);
}

CONV3D_POLYPHASE_CONTRACT_INLINE bool IsSupportedStride(uint32_t stride)
{
    return stride >= kPolyphaseStrideMin && stride <= kPolyphaseStrideMax;
}

CONV3D_POLYPHASE_CONTRACT_INLINE bool IsSupportedBranch(uint32_t branch)
{
    return branch == kBranchS2Preserve;
}

CONV3D_POLYPHASE_CONTRACT_INLINE bool IsNoBiasLaunch(
    bool biasIsNull, uint32_t abiVersion, uint32_t branch, uint32_t postBias,
    uint32_t isBiasFullLoad)
{
    return biasIsNull && abiVersion == kAbiVersion && IsSupportedBranch(branch) &&
           postBias == 0U && isBiasFullLoad == 0U;
}

constexpr uint64_t kUint64Max = ~static_cast<uint64_t>(0U);
constexpr uint64_t kUint32Max = (static_cast<uint64_t>(1U) << 32U) - 1U;
constexpr uint64_t kUint16Max = (static_cast<uint64_t>(1U) << 16U) - 1U;
constexpr uint64_t kInt64Max = (static_cast<uint64_t>(1U) << 63U) - 1U;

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

constexpr uint64_t kRawTilingKey = 184549380ULL;

static_assert(EncodeTilingKey(kLoadB2, kKernelSplit, kGroupMode, kIsBasic, kLoadB1) == kRawTilingKey,
              "polyphase selector 与 tiling key 必须一致");

#undef CONV3D_POLYPHASE_CONTRACT_INLINE

} // namespace Conv3DPolyphaseContract

#endif // CONV3D_DX_POLYPHASE_CONTRACT_H
