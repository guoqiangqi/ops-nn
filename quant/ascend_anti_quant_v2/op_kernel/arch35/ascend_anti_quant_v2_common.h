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
 * \file ascend_anti_quant_v2_common.h
 * \brief ascendantiquantv2 kernel base
 */

#ifndef QUANTIZE_H
#define QUANTIZE_H

#include "kernel_operator.h"
#include "kernel_operator_intf.h"

namespace AscendAntiQuantV2 {
using namespace AscendC;
/**
 * \brief Type mapping helper
 */

__aicore__ inline constexpr uint32_t GetUbBlockSize()
{
    return 32U;
}

/*!
 * \brief Free helpers for scale/offset copy-in (shared across per_tensor/per_channel variants)
 */
template <int32_t BufferNum, typename T1>
__aicore__ inline void CopyInScaleDataCopy(TQue<QuePosition::VECIN, BufferNum>& inQueue,
    GlobalTensor<T1>& scaleGm, int64_t sLen, int64_t sInOffset)
{
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = sLen * sizeof(T1);
    copyParams.dstStride = 0;
    copyParams.srcStride = 0;
    copyParams.rsv = 0;
    LocalTensor<T1> sLocal = inQueue.template AllocTensor<T1>();
    DataCopyPad(sLocal, scaleGm[sInOffset], copyParams, {false, 0, 0, 0});
    inQueue.EnQue(sLocal);
}

template <int32_t BufferNum, typename T1>
__aicore__ inline void CopyInScaleMultiCopy(TQue<QuePosition::VECIN, BufferNum>& inQueue,
    GlobalTensor<T1>& scaleGm, int64_t sLen, int64_t sInOffset, int64_t baseN)
{
    LocalTensor<T1> sLocal = inQueue.template AllocTensor<T1>();
    static constexpr AscendC::MultiCopyConfig copyConfig = {false, 0, 0, false};
    MultiCopyLoopInfo<2> copyLoopInfo;
    copyLoopInfo.loopSrcStride[0] = 1;
    copyLoopInfo.loopSrcStride[1] = 0;
    copyLoopInfo.loopDstStride[0] = 1;
    copyLoopInfo.loopDstStride[1] = sLen;
    copyLoopInfo.loopSize[0] = sLen;
    copyLoopInfo.loopSize[1] = baseN;
    T1 constValue = 0;
    AscendC::MultiCopyParams<T1, 2> copyParams = {copyLoopInfo, constValue};
    AscendC::DataCopy<T1, 2, copyConfig>(sLocal, scaleGm[sInOffset], copyParams);
    inQueue.EnQue(sLocal);
}

/*!
 * \brief Free helpers for offset copy-in (mirror of scale helpers, T2 instead of T1)
 */
template <int32_t BufferNum, typename T2>
__aicore__ inline void CopyInOffsetDataCopy(TQue<QuePosition::VECIN, BufferNum>& inQueue,
    GlobalTensor<T2>& offsetGm, int64_t sLen, int64_t sInOffset)
{
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = sLen * sizeof(T2);
    copyParams.dstStride = 0;
    copyParams.srcStride = 0;
    copyParams.rsv = 0;
    LocalTensor<T2> oLocal = inQueue.template AllocTensor<T2>();
    DataCopyPad(oLocal, offsetGm[sInOffset], copyParams, {false, 0, 0, 0});
    inQueue.EnQue(oLocal);
}

template <int32_t BufferNum, typename T2>
__aicore__ inline void CopyInOffsetMultiCopy(TQue<QuePosition::VECIN, BufferNum>& inQueue,
    GlobalTensor<T2>& offsetGm, int64_t sLen, int64_t sInOffset, int64_t baseN)
{
    LocalTensor<T2> oLocal = inQueue.template AllocTensor<T2>();
    static constexpr AscendC::MultiCopyConfig copyConfig = {false, 0, 0, false};
    MultiCopyLoopInfo<2> copyLoopInfo;
    copyLoopInfo.loopSrcStride[0] = 1;
    copyLoopInfo.loopSrcStride[1] = 0;
    copyLoopInfo.loopDstStride[0] = 1;
    copyLoopInfo.loopDstStride[1] = sLen;
    copyLoopInfo.loopSize[0] = sLen;
    copyLoopInfo.loopSize[1] = baseN;
    T2 constValue = 0;
    AscendC::MultiCopyParams<T2, 2> copyParams = {copyLoopInfo, constValue};
    AscendC::DataCopy<T2, 2, copyConfig>(oLocal, offsetGm[sInOffset], copyParams);
    inQueue.EnQue(oLocal);
}

/*!
 * \brief Free helpers for core-block parsing (each variant used by a different subclass group)
 */
__aicore__ inline void ParseCoreBlocksPerChannel(const AscendAntiQuantV2TilingData* tilingData,
    int32_t blockIdx, int64_t& blockN, int64_t& blockLen)
{
    if (tilingData->blockAxis == 0) {
        if (blockIdx == tilingData->numCore - 1) {
            blockN = tilingData->blockTailFactor;
        } else {
            blockN = tilingData->blockFactor;
        }
        blockLen = tilingData->dim1;
    } else if (tilingData->blockAxis == 1) {
        blockN = tilingData->dim0;
        if (blockIdx == tilingData->numCore - 1) {
            blockLen = tilingData->blockTailFactor;
        } else {
            blockLen = tilingData->blockFactor;
        }
    }
}

__aicore__ inline void ParseCoreBlocksPerHead(const AscendAntiQuantV2TilingData* tilingData,
    int32_t blockIdx, int64_t& blockN, int64_t& blockS, int64_t& blockLen)
{
    if (tilingData->blockAxis == 0) {
        if (blockIdx == tilingData->numCore - 1) {
            blockS = tilingData->blockTailFactor;
        } else {
            blockS = tilingData->blockFactor;
        }
        blockN = tilingData->dim1;
        blockLen = tilingData->dim2;
    } else if (tilingData->blockAxis == 1) {
        if (blockIdx % tilingData->blockUnion == tilingData->blockUnion - 1) {
            blockN = tilingData->blockTailFactor;
        } else {
            blockN = tilingData->blockFactor;
        }
        blockLen = tilingData->dim2;
    } else {
        blockN = 1;
        if (blockIdx % tilingData->blockUnion == tilingData->blockUnion - 1) {
            blockLen = tilingData->blockTailFactor;
        } else {
            blockLen = tilingData->blockFactor;
        }
    }
}

__aicore__ inline void ParseCoreBlocksPerHeadNddma(const AscendAntiQuantV2TilingData* tilingData,
    int32_t blockIdx, int64_t& blockN, int64_t& blockS, int64_t& blockLen)
{
    if (tilingData->blockAxis == 0) {
        if (blockIdx == tilingData->numCore - 1) {
            blockS = tilingData->blockTailFactor;
        } else {
            blockS = tilingData->blockFactor;
        }
        blockN = tilingData->dim1;
        blockLen = tilingData->dim2;
    } else {
        if (blockIdx % tilingData->blockUnion == tilingData->blockUnion - 1) {
            blockN = tilingData->blockTailFactor;
        } else {
            blockN = tilingData->blockFactor;
        }
        blockLen = tilingData->dim2;
    }
}

/*!
 * \brief Free helper for X copy-in via DataCopyPad (shared across per_tensor/per_channel variants)
 */
template <typename T, int32_t BufferNum>
__aicore__ inline void CopyInXDataCopy(TQue<QuePosition::VECIN, BufferNum>& inQueue,
    GlobalTensor<uint8_t>& xGm, const AscendAntiQuantV2TilingData* tilingData,
    int64_t xN, int64_t xLen, int64_t xInOffset)
{
    if constexpr (IsSameType<T, int4b_t>::value) {
        xInOffset = xInOffset >> 1;
    }
    LocalTensor<uint8_t> xLocal = inQueue.template AllocTensor<uint8_t>();
    DataCopyExtParams copyParams;
    DataCopyPadExtParams<uint8_t> padParams = {false, 0, 0, 0};
    using xCopyDtype = std::conditional_t<IsSameType<T, int4b_t>::value, uint8_t, T>;
    constexpr int64_t BLOCK_SIZE = 32;
    constexpr int64_t INT4_NUMS_IN_INT8_SPACE = 2;
    const int64_t dim1 = tilingData->dim1;
    const int64_t baseLen = tilingData->baseLen;
    int64_t xLenReal = xLen;
    if constexpr (IsSameType<T, int4b_t>::value) {
        xLenReal = xLenReal / INT4_NUMS_IN_INT8_SPACE;
        copyParams.blockLen = xLenReal * sizeof(xCopyDtype);
    } else {
        copyParams.blockLen = xLenReal * sizeof(xCopyDtype);
    }
    copyParams.blockCount = xN;
    if (dim1 > xLen) {
        if constexpr (IsSameType<T, int4b_t>::value) {
            copyParams.srcStride = (dim1 - xLen) * sizeof(xCopyDtype) / INT4_NUMS_IN_INT8_SPACE;
        } else {
            copyParams.srcStride = (dim1 - xLen) * sizeof(xCopyDtype);
        }
    } else {
        copyParams.srcStride = 0;
    }
    if (baseLen > xLenReal) {
        copyParams.dstStride = (baseLen - xLenReal) * sizeof(xCopyDtype) / BLOCK_SIZE;
    } else {
        copyParams.dstStride = 0;
    }
    DataCopyPad<uint8_t>(xLocal, xGm[xInOffset], copyParams, padParams);
    inQueue.EnQue(xLocal);
}

template <typename T, typename T1, typename T2, typename U, uint64_t SqrtMode>
class AscendAntiQuantV2Base {
public:
    __aicore__ inline AscendAntiQuantV2Base(){};

protected:
    using xCopyDtype = std::conditional_t<IsSameType<T, int4b_t>::value, uint8_t, T>;
    __aicore__ inline void GetOutCopyParams(
        int64_t dim1, int64_t baseLen, int64_t yN, int64_t yLen, DataCopyExtParams& copyParams);
    __aicore__ inline int64_t CeilAlign(int64_t i, int64_t align);
    __aicore__ inline void LoadAndCastX(AscendC::Reg::RegTensor<xCopyDtype>& vregX,
        AscendC::Reg::RegTensor<half>& vregHalfX, AscendC::Reg::RegTensor<float>& vregFloatX,
        __local_mem__ xCopyDtype* xBaseAddr, uint16_t loopIdx, uint32_t rowOffset,
        AscendC::Reg::MaskReg& mask);
    template <typename TD, AscendC::Reg::LoadDist Fp32Dist, AscendC::Reg::LoadDist LowpDist>
    __aicore__ inline void LoadAndCastParam(AscendC::Reg::RegTensor<TD>& vregD,
        AscendC::Reg::RegTensor<float>& vregFloatD, __local_mem__ TD* dBaseAddr,
        uint32_t elemOffset, AscendC::Reg::MaskReg& mask);
    __aicore__ inline void CastAndStoreY(AscendC::Reg::RegTensor<U>& vregY,
        AscendC::Reg::RegTensor<float>& vregFloatY, __local_mem__ U* outBaseAddr,
        uint16_t loopIdx, uint32_t rowOffset, AscendC::Reg::MaskReg& mask);

protected:
    constexpr static int32_t BLOCK_SIZE = GetUbBlockSize();
    constexpr static int64_t INT4_NUMS_IN_INT8_SPACE = 2;
    constexpr static uint8_t MULTI_COPY_DIM = 2;
    constexpr static uint16_t VL_ = AscendC::VECTOR_REG_WIDTH / sizeof(float);
    constexpr static uint16_t HalfVL_ = VL_ / 2;

protected:
    constexpr static AscendC::Reg::CastTrait CAST_TRAIT_INT8_TO_HALF = {
        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
        AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

    constexpr static AscendC::Reg::CastTrait CAST_TRAIT_HALF_TO_FP32 = {
        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
        AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

    constexpr static AscendC::Reg::CastTrait CAST_TRAIT_BF16_TO_FP32 = {
        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
        AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

    constexpr static AscendC::Reg::CastTrait CAST_TRAIT_HIFP8_TO_FP32 = {
        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
        AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

    constexpr static AscendC::Reg::CastTrait CAST_TRAIT_FP8E5M2_TO_FP32 = {
        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
        AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

    constexpr static AscendC::Reg::CastTrait CAST_TRAIT_FP8E4M3_TO_FP32 = {
        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
        AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

    constexpr static AscendC::Reg::CastTrait CAST_TRAIT_FP32_TO_HALF = {
        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
        AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

    constexpr static AscendC::Reg::CastTrait CAST_TRAIT_FP32_TO_BF16 = {
        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
        AscendC::Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
};

template <typename T, typename T1, typename T2, typename U, uint64_t SqrtMode>
__aicore__ inline int64_t AscendAntiQuantV2Base<T, T1, T2, U, SqrtMode>::CeilAlign(int64_t i, int64_t align)
{
    if (align == 0) {
        return i;
    }
    return (i + align - 1) / align * align;
}

template <typename T, typename T1, typename T2, typename U, uint64_t SqrtMode>
__aicore__ inline void AscendAntiQuantV2Base<T, T1, T2, U, SqrtMode>::GetOutCopyParams(
    int64_t dim1, int64_t baseLen, int64_t yN, int64_t yLen, DataCopyExtParams& copyParams)
{
    copyParams.blockCount = yN;
    copyParams.blockLen = yLen * sizeof(U);
    if (dim1 > yLen) {
        copyParams.dstStride = (dim1 - yLen) * sizeof(U);
    } else {
        copyParams.dstStride = 0;
    }
    if (baseLen > yLen) {
        copyParams.srcStride = (baseLen - yLen) * sizeof(U) / BLOCK_SIZE;
    } else {
        copyParams.srcStride = 0;
    }
    copyParams.rsv = 0;
}

template <typename T, typename T1, typename T2, typename U, uint64_t SqrtMode>
__aicore__ inline void AscendAntiQuantV2Base<T, T1, T2, U, SqrtMode>::LoadAndCastX(
    AscendC::Reg::RegTensor<xCopyDtype>& vregX, AscendC::Reg::RegTensor<half>& vregHalfX,
    AscendC::Reg::RegTensor<float>& vregFloatX, __local_mem__ xCopyDtype* xBaseAddr,
    uint16_t loopIdx, uint32_t rowOffset, AscendC::Reg::MaskReg& mask)
{
    if constexpr (IsSameType<T, hifloat8_t>::value) {
        AscendC::Reg::DataCopy<T, AscendC::Reg::LoadDist::DIST_UNPACK4_B8>(
            vregX, xBaseAddr + loopIdx * VL_ + rowOffset);
        AscendC::Reg::Cast<float, T, CAST_TRAIT_HIFP8_TO_FP32>(vregFloatX, vregX, mask);
    } else if constexpr (IsSameType<T, fp8_e5m2_t>::value) {
        AscendC::Reg::DataCopy<T, AscendC::Reg::LoadDist::DIST_UNPACK4_B8>(
            vregX, xBaseAddr + loopIdx * VL_ + rowOffset);
        AscendC::Reg::Cast<float, T, CAST_TRAIT_FP8E5M2_TO_FP32>(vregFloatX, vregX, mask);
    } else if constexpr (IsSameType<T, fp8_e4m3fn_t>::value) {
        AscendC::Reg::DataCopy<T, AscendC::Reg::LoadDist::DIST_UNPACK4_B8>(
            vregX, xBaseAddr + loopIdx * VL_ + rowOffset);
        AscendC::Reg::Cast<float, T, CAST_TRAIT_FP8E4M3_TO_FP32>(vregFloatX, vregX, mask);
    } else if constexpr (IsSameType<T, int8_t>::value) {
        AscendC::Reg::DataCopy<T, AscendC::Reg::LoadDist::DIST_UNPACK4_B8>(
            vregX, xBaseAddr + loopIdx * VL_ + rowOffset);
        AscendC::Reg::Cast<half, T, CAST_TRAIT_INT8_TO_HALF>(vregHalfX, vregX, mask);
        AscendC::Reg::Cast<float, half, CAST_TRAIT_HALF_TO_FP32>(vregFloatX, vregHalfX, mask);
    } else if constexpr (IsSameType<T, int4b_t>::value) {
        AscendC::Reg::RegTensor<half> vregTmpX;
        AscendC::Reg::RegTensor<uint16_t> vregTmpU16X;
        AscendC::Reg::DataCopy<xCopyDtype, AscendC::Reg::LoadDist::DIST_UNPACK4_B8>(
            vregX, xBaseAddr + loopIdx * HalfVL_ + rowOffset);
        AscendC::Reg::Cast<half, int4x2_t, CAST_TRAIT_INT8_TO_HALF>(
            (AscendC::Reg::RegTensor<half>&)vregTmpU16X,
            (AscendC::Reg::RegTensor<int4x2_t>&)vregX, mask);
        AscendC::Reg::UnPack((AscendC::Reg::RegTensor<uint32_t>&)vregTmpX, vregTmpU16X);
        AscendC::Reg::Cast<float, half, CAST_TRAIT_HALF_TO_FP32>(vregFloatX, vregTmpX, mask);
    }
}

template <typename T, typename T1, typename T2, typename U, uint64_t SqrtMode>
template <typename TD, AscendC::Reg::LoadDist Fp32Dist, AscendC::Reg::LoadDist LowpDist>
__aicore__ inline void AscendAntiQuantV2Base<T, T1, T2, U, SqrtMode>::LoadAndCastParam(
    AscendC::Reg::RegTensor<TD>& vregD, AscendC::Reg::RegTensor<float>& vregFloatD,
    __local_mem__ TD* dBaseAddr, uint32_t elemOffset, AscendC::Reg::MaskReg& mask)
{
    if constexpr (IsSameType<TD, float>::value) {
        AscendC::Reg::DataCopy<float, Fp32Dist>(vregFloatD, dBaseAddr + elemOffset);
    } else if constexpr (IsSameType<TD, bfloat16_t>::value) {
        AscendC::Reg::DataCopy<TD, LowpDist>(vregD, dBaseAddr + elemOffset);
        AscendC::Reg::Cast<float, TD, CAST_TRAIT_BF16_TO_FP32>(vregFloatD, vregD, mask);
    }
}

template <typename T, typename T1, typename T2, typename U, uint64_t SqrtMode>
__aicore__ inline void AscendAntiQuantV2Base<T, T1, T2, U, SqrtMode>::CastAndStoreY(
    AscendC::Reg::RegTensor<U>& vregY, AscendC::Reg::RegTensor<float>& vregFloatY,
    __local_mem__ U* outBaseAddr, uint16_t loopIdx, uint32_t rowOffset, AscendC::Reg::MaskReg& mask)
{
    if constexpr (IsSameType<U, half>::value) {
        AscendC::Reg::Cast<half, float, CAST_TRAIT_FP32_TO_HALF>(vregY, vregFloatY, mask);
        AscendC::Reg::DataCopy<U, AscendC::Reg::StoreDist::DIST_PACK_B32>(
            outBaseAddr + loopIdx * VL_ + rowOffset, vregY, mask);
    } else if constexpr (IsSameType<U, bfloat16_t>::value) {
        AscendC::Reg::Cast<U, float, CAST_TRAIT_FP32_TO_BF16>(vregY, vregFloatY, mask);
        AscendC::Reg::DataCopy<U, AscendC::Reg::StoreDist::DIST_PACK_B32>(
            outBaseAddr + loopIdx * VL_ + rowOffset, vregY, mask);
    }
}

} // namespace AscendAntiQuantV2

#endif
