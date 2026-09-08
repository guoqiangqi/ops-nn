/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * InnerProduct 1D W tile 的 selector、局部窗与资源派生合同。
 */
#ifndef CONV3D_DX_INNER_PRODUCT_W_TILE_CONTRACT_H
#define CONV3D_DX_INNER_PRODUCT_W_TILE_CONTRACT_H

#include <cstdint>

#include "conv3d_dx_safe_math.h"

#define CONV3D_DX_INNER_PRODUCT_W_TILE_1D_LOAD_B2 2
#define CONV3D_DX_INNER_PRODUCT_W_TILE_1D_KERNEL_SPLIT 0
#define CONV3D_DX_INNER_PRODUCT_W_TILE_1D_GROUP_MODE 0
#define CONV3D_DX_INNER_PRODUCT_W_TILE_1D_IS_BASIC 1
#define CONV3D_DX_INNER_PRODUCT_W_TILE_1D_LOAD_B1 5

namespace Conv3DInnerProductWTileContract {

#if defined(__CCE_AICORE__)
#define CONV3D_INNER_PRODUCT_W_TILE_CONTRACT_INLINE __aicore__ inline
#else
#define CONV3D_INNER_PRODUCT_W_TILE_CONTRACT_INLINE inline
#endif

constexpr uint8_t kOneDimLoadB2 = CONV3D_DX_INNER_PRODUCT_W_TILE_1D_LOAD_B2;
constexpr uint8_t kOneDimKernelSplit = CONV3D_DX_INNER_PRODUCT_W_TILE_1D_KERNEL_SPLIT;
constexpr uint8_t kOneDimGroupMode = CONV3D_DX_INNER_PRODUCT_W_TILE_1D_GROUP_MODE;
constexpr bool kOneDimIsBasic = CONV3D_DX_INNER_PRODUCT_W_TILE_1D_IS_BASIC != 0;
constexpr uint8_t kOneDimLoadB1 = CONV3D_DX_INNER_PRODUCT_W_TILE_1D_LOAD_B1;
constexpr uint8_t kOneDimRowCLoadB1 = 0U;
constexpr uint64_t kUint64Max = ~static_cast<uint64_t>(0U);
constexpr uint64_t kUint32Max = (static_cast<uint64_t>(1U) << 32U) - 1U;
constexpr int64_t kInt64Max = static_cast<int64_t>(kUint64Max >> 1U);
constexpr uint64_t kCubeBlock = 16U;
constexpr uint64_t kBiasAlignBytes = kCubeBlock * sizeof(uint32_t);

constexpr bool IsOneDimSelectorTuple(uint8_t loadB2, uint8_t kernelSplit, uint8_t groupMode,
                                     bool isBasic, uint8_t loadB1)
{
    return loadB2 == kOneDimLoadB2 && kernelSplit == kOneDimKernelSplit &&
           groupMode == kOneDimGroupMode && isBasic == kOneDimIsBasic &&
           loadB1 == kOneDimLoadB1;
}

constexpr uint8_t NormalizeRowCLoadB1(uint8_t loadB2, uint8_t kernelSplit, uint8_t groupMode,
                                      bool isBasic, uint8_t loadB1)
{
    return IsOneDimSelectorTuple(loadB2, kernelSplit, groupMode, isBasic, loadB1) ?
               kOneDimRowCLoadB1 : loadB1;
}

struct OneDimRowCA1Window {
    int64_t planeStart = 0;
    uint64_t localWidth = 0U;
    uint64_t sourceStart = 0U;
    uint64_t sourceCount = 0U;
    uint64_t destinationStart = 0U;
};

CONV3D_INNER_PRODUCT_W_TILE_CONTRACT_INLINE bool DeriveOneDimRowCA1Window(
    uint64_t outputStart, uint64_t tileWidth, uint64_t inputWidth, uint64_t stride,
    int64_t backpropPadLeft, uint64_t expandedInputWidth, uint64_t effectiveKernelWidth,
    OneDimRowCA1Window& window)
{
    window = {};
    if (tileWidth == 0U || inputWidth == 0U || stride == 0U || expandedInputWidth == 0U ||
        effectiveKernelWidth == 0U || outputStart > static_cast<uint64_t>(kInt64Max) ||
        expandedInputWidth - 1U > static_cast<uint64_t>(kInt64Max)) {
        return false;
    }
    uint64_t localWidth = 0U;
    if (!Conv3DDxSafeMath::TryAddU64(tileWidth, effectiveKernelWidth - 1U, localWidth) ||
        localWidth > static_cast<uint64_t>(kInt64Max)) {
        return false;
    }

    int64_t planeStart = 0;
    if (backpropPadLeft < 0) {
        const uint64_t rightShift = static_cast<uint64_t>(-(backpropPadLeft + 1)) + 1U;
        uint64_t shifted = 0U;
        if (!Conv3DDxSafeMath::TryAddU64(outputStart, rightShift, shifted) ||
            shifted > static_cast<uint64_t>(kInt64Max)) {
            return false;
        }
        planeStart = static_cast<int64_t>(shifted);
    } else {
        const uint64_t leftShift = static_cast<uint64_t>(backpropPadLeft);
        planeStart = outputStart >= leftShift ? static_cast<int64_t>(outputStart - leftShift) :
                                               -static_cast<int64_t>(leftShift - outputStart);
    }
    if (planeStart > kInt64Max - static_cast<int64_t>(localWidth - 1U)) {
        return false;
    }
    const int64_t planeEnd = planeStart + static_cast<int64_t>(localWidth - 1U);
    const int64_t validStart = planeStart > 0 ? planeStart : 0;
    const int64_t expandedEnd = static_cast<int64_t>(expandedInputWidth - 1U);
    const int64_t validEnd = planeEnd < expandedEnd ? planeEnd : expandedEnd;

    window.planeStart = planeStart;
    window.localWidth = localWidth;
    if (validStart > validEnd) {
        return true;
    }
    const uint64_t validStartU = static_cast<uint64_t>(validStart);
    const uint64_t sourceStart = validStartU / stride + static_cast<uint64_t>(validStartU % stride != 0U);
    uint64_t sourceEnd = static_cast<uint64_t>(validEnd) / stride;
    if (sourceStart >= inputWidth) {
        return true;
    }
    if (sourceEnd >= inputWidth) {
        sourceEnd = inputWidth - 1U;
    }
    if (sourceStart > sourceEnd) {
        return true;
    }
    uint64_t sourcePosition = 0U;
    if (!Conv3DDxSafeMath::TryMulU64(sourceStart, stride, sourcePosition) ||
        sourcePosition > static_cast<uint64_t>(kInt64Max) ||
        static_cast<int64_t>(sourcePosition) < planeStart) {
        return false;
    }
    window.sourceStart = sourceStart;
    window.sourceCount = sourceEnd - sourceStart + 1U;
    window.destinationStart = static_cast<uint64_t>(static_cast<int64_t>(sourcePosition) - planeStart);
    return window.destinationStart < localWidth;
}

struct OneDimRowCResourceFields {
    uint64_t singleCoreM = 0U;
    uint64_t singleCoreCin = 0U;
    uint64_t baseM = 0U;
    uint64_t baseN = 0U;
    uint64_t baseK = 0U;
    uint64_t effectiveKernelWidth = 0U;
    uint64_t a1Channels = 0U;
    uint64_t aElementBytes = 0U;
    uint64_t bElementBytes = 0U;
    uint64_t biasElementBytes = 0U;
    uint64_t l0cElementBytes = 0U;
    uint8_t al1Pbuffer = 0U;
    uint8_t bl1Pbuffer = 0U;
    uint8_t cl0Pbuffer = 0U;
    bool hasBias = false;
    bool isBiasFullLoad = false;
};

struct OneDimRowCResourceUsage {
    uint64_t localA1Width = 0U;
    uint64_t a1Bytes = 0U;
    uint64_t b1Bytes = 0U;
    uint64_t biasL1Bytes = 0U;
    uint64_t biasBtBytes = 0U;
    uint64_t l1Bytes = 0U;
    uint64_t l0AActiveBytes = 0U;
    uint64_t l0BActiveBytes = 0U;
    uint64_t l0CActiveBytes = 0U;
    uint64_t userWorkspaceBytes = 0U;
};

CONV3D_INNER_PRODUCT_W_TILE_CONTRACT_INLINE bool DeriveOneDimRowCResourceUsage(
    const OneDimRowCResourceFields& fields, OneDimRowCResourceUsage& usage)
{
    usage = {};
    if (fields.singleCoreM == 0U || fields.singleCoreCin == 0U || fields.baseM == 0U ||
        fields.baseN == 0U || fields.baseK == 0U || fields.effectiveKernelWidth == 0U ||
        fields.a1Channels == 0U || fields.aElementBytes == 0U || fields.bElementBytes == 0U ||
        fields.l0cElementBytes == 0U || fields.al1Pbuffer == 0U || fields.bl1Pbuffer == 0U ||
        fields.cl0Pbuffer == 0U) {
        return false;
    }
    uint64_t alignedM = 0U;
    uint64_t alignedN = 0U;
    uint64_t a1Resident = 0U;
    uint64_t b1Resident = 0U;
    if (!Conv3DDxSafeMath::TryAddU64(
            fields.singleCoreM, fields.effectiveKernelWidth - 1U, usage.localA1Width) ||
        !Conv3DDxSafeMath::TryMulU64(usage.localA1Width, fields.a1Channels, usage.a1Bytes) ||
        !Conv3DDxSafeMath::TryMulU64(usage.a1Bytes, fields.aElementBytes, usage.a1Bytes) ||
        !Conv3DDxSafeMath::TryMulU64(fields.baseN, fields.baseK, usage.b1Bytes) ||
        !Conv3DDxSafeMath::TryMulU64(usage.b1Bytes, fields.bElementBytes, usage.b1Bytes) ||
        !Conv3DDxSafeMath::TryMulU64(usage.a1Bytes, fields.al1Pbuffer, a1Resident) ||
        !Conv3DDxSafeMath::TryMulU64(usage.b1Bytes, fields.bl1Pbuffer, b1Resident) ||
        !Conv3DDxSafeMath::TryAddU64(a1Resident, b1Resident, usage.l1Bytes) ||
        !Conv3DDxSafeMath::TryCeilAlignU64(fields.baseM, kCubeBlock, alignedM) ||
        !Conv3DDxSafeMath::TryCeilAlignU64(fields.baseN, kCubeBlock, alignedN) ||
        !Conv3DDxSafeMath::TryMulU64(alignedM, fields.baseK, usage.l0AActiveBytes) ||
        !Conv3DDxSafeMath::TryMulU64(
            usage.l0AActiveBytes, fields.aElementBytes, usage.l0AActiveBytes) ||
        !Conv3DDxSafeMath::TryMulU64(alignedN, fields.baseK, usage.l0BActiveBytes) ||
        !Conv3DDxSafeMath::TryMulU64(
            usage.l0BActiveBytes, fields.bElementBytes, usage.l0BActiveBytes) ||
        !Conv3DDxSafeMath::TryMulU64(alignedM, alignedN, usage.l0CActiveBytes) ||
        !Conv3DDxSafeMath::TryMulU64(
            usage.l0CActiveBytes, fields.l0cElementBytes, usage.l0CActiveBytes) ||
        !Conv3DDxSafeMath::TryMulU64(
            usage.l0CActiveBytes, fields.cl0Pbuffer, usage.l0CActiveBytes)) {
        return false;
    }
    if (fields.hasBias) {
        const uint64_t biasElements = fields.isBiasFullLoad ? fields.singleCoreCin : fields.baseN;
        uint64_t biasBytes = 0U;
        if (fields.biasElementBytes == 0U ||
            !Conv3DDxSafeMath::TryMulU64(biasElements, fields.biasElementBytes, biasBytes) ||
            !Conv3DDxSafeMath::TryCeilAlignU64(biasBytes, kBiasAlignBytes, usage.biasL1Bytes) ||
            !Conv3DDxSafeMath::TryAddU64(usage.l1Bytes, usage.biasL1Bytes, usage.l1Bytes)) {
            return false;
        }
        usage.biasBtBytes = usage.biasL1Bytes;
    }
    return true;
}

constexpr uint64_t EncodeTilingKey(uint8_t loadB2, uint8_t kernelSplit, uint8_t groupMode,
                                   bool isBasic, uint8_t loadB1)
{
    return static_cast<uint64_t>(loadB2) | (static_cast<uint64_t>(kernelSplit) << 8U) |
           (static_cast<uint64_t>(groupMode) << 16U) |
           (static_cast<uint64_t>(isBasic ? 1U : 0U) << 24U) |
           (static_cast<uint64_t>(loadB1) << 25U);
}

constexpr uint64_t kOneDimRawTilingKey = 184549378ULL;

static_assert(EncodeTilingKey(kOneDimLoadB2, kOneDimKernelSplit, kOneDimGroupMode,
                              kOneDimIsBasic, kOneDimLoadB1) == kOneDimRawTilingKey,
              "1D W tile selector 与 tiling key 必须一致");

#undef CONV3D_INNER_PRODUCT_W_TILE_CONTRACT_INLINE

} // namespace Conv3DInnerProductWTileContract

#endif // CONV3D_DX_INNER_PRODUCT_W_TILE_CONTRACT_H
