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
 * \file swiglu_group_quant_with_dual_axis_common.h
 * \brief Scheduling helpers used by the dual-axis kernel stages.
 */
#ifndef OPS_NN_SWIGLU_GROUP_QUANT_WITH_DUAL_AXIS_COMMON_H
#define OPS_NN_SWIGLU_GROUP_QUANT_WITH_DUAL_AXIS_COMMON_H

#include "kernel_operator.h"
#include "../../inc/swiglu_group_quant_axis1_common.h"
#include "../../inc/swiglu_group_quant_axis1_task.h"

namespace SwigluGroupQuant {
using namespace AscendC;
using namespace AscendC::Reg;
using AscendC::Reg::MaskReg;
using AscendC::Reg::RegTensor;

// ---- element geometry and MX scale constants ----
constexpr int32_t BLOCK_SIZE = 32;
constexpr int32_t VL_FP32 = 64;
constexpr uint32_t INV_FP8_E5M2_MAX_VALUE = 0x37924925;
constexpr uint32_t INV_FP8_E4M3_MAX_VALUE = 0x3b124925;
constexpr uint32_t FAST_LOG_AND_VALUE1 = 0xFF;
constexpr uint32_t FAST_LOG_AND_VALUE2 = (((uint32_t)1 << (uint32_t)23) - (uint32_t)1);
constexpr uint32_t REPEAT_SIZE = 256;

// ---- integer helpers ----
__aicore__ inline int32_t CeilDiv(int32_t a, int b)
{
    if (b == 0) {
        return a;
    }
    return (a + b - 1) / b;
}

__aicore__ inline int32_t CeilAlign(int32_t a, int b) { return CeilDiv(a, b) * b; }

template <typename T>
__aicore__ inline int32_t RoundUp(int32_t num)
{
    int32_t elemNum = BLOCK_SIZE / sizeof(T);
    return CeilAlign(num, elemNum);
}

// ---- cast traits ----
constexpr AscendC::Reg::CastTrait castTraitB162B32Even = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr AscendC::Reg::CastTrait castTraitB322B16Even = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr AscendC::Reg::CastTrait castTraitF32toFp8Even = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};
constexpr AscendC::Reg::CastTrait traitB16ToB32Layout0 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr AscendC::Reg::CastTrait traitB16ToB32Layout1 = {
    AscendC::Reg::RegLayout::ONE,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

// ---- tile load / store ----
template <typename T>
__simd_callee__ inline void LoadInputData(RegTensor<float>& dst, __ubuf__ T* src, MaskReg pregLoop, uint32_t srcOffset)
{
    if constexpr (IsSameType<T, float>::value) {
        LoadAlign(dst, src + srcOffset);
    } else if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
        RegTensor<T> tmp;
        LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(tmp, src + srcOffset);
        Cast<float, T, castTraitB162B32Even>(dst, tmp, pregLoop);
    }
}

template <typename T>
__simd_callee__ inline void StoreOutputData(__ubuf__ T* dst, RegTensor<float>& src, MaskReg pregLoop,
                                            uint32_t dstOffset)
{
    if constexpr (IsSameType<T, float>::value) {
        StoreAlign(dst + dstOffset, src, pregLoop);
    } else if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
        RegTensor<T> tmp;
        Cast<T, float, castTraitB322B16Even>(tmp, src, pregLoop);
        StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst + dstOffset, tmp, pregLoop);
    } else if constexpr (IsSameType<T, fp8_e4m3fn_t>::value || IsSameType<T, fp8_e5m2_t>::value) {
        RegTensor<T> tmp;
        Cast<T, float, castTraitF32toFp8Even>(tmp, src, pregLoop);
        StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK4_B32>(dst + dstOffset, tmp, pregLoop);
    }
}

// ---- global <-> local copy ----
template <typename T>
__aicore__ inline void CopyIn(const GlobalTensor<T>& inputGm, const LocalTensor<T>& inputTensor, const uint16_t nBurst,
                              const uint32_t copyLen, uint32_t srcStride = 0)
{
    DataCopyPadExtParams<T> dataCopyPadExtParams;
    dataCopyPadExtParams.isPad = false;
    dataCopyPadExtParams.leftPadding = 0;
    dataCopyPadExtParams.rightPadding = 0;
    dataCopyPadExtParams.paddingValue = 0;

    DataCopyExtParams dataCoptExtParams;
    dataCoptExtParams.blockCount = nBurst;
    dataCoptExtParams.blockLen = copyLen * sizeof(T);
    dataCoptExtParams.srcStride = srcStride * sizeof(T);
    dataCoptExtParams.dstStride = 0;
    DataCopyPad(inputTensor, inputGm, dataCoptExtParams, dataCopyPadExtParams);
}

template <typename T, AscendC::PaddingMode mode = AscendC::PaddingMode::Normal>
__aicore__ inline void CopyOut(const LocalTensor<T>& outputTensor, const GlobalTensor<T>& outputGm,
                               const uint16_t nBurst, const uint32_t copyLen, uint32_t dstStride = 0)
{
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = nBurst;
    dataCopyParams.blockLen = copyLen * sizeof(T);
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = dstStride * sizeof(T);
    DataCopyPad<T, mode>(outputGm, outputTensor, dataCopyParams);
}

} // namespace SwigluGroupQuant

namespace SwigluGroupQuantWithAttrs {
using namespace AscendC;
using namespace AscendC::Reg;
using SwigluGroupQuantAxis1::ActivationWithAttrs;
using SwigluGroupQuantAxis1::ApplyWeight;
using SwigluGroupQuantAxis1::EncodeMxScale;
using SwigluGroupQuantAxis1::LoadInput;
using SwigluGroupQuantAxis1::LoadWeight;
using SwigluGroupQuantAxis1::QuantizeAndStore;
using SwigluGroupQuantAxis1::ReduceMxAmax;
using SwigluGroupQuantAxis1::RoundToInput;
using SwigluGroupQuantAxis1::StoreInput;

// Keep the route-2 names local while sourcing their values from the shared
// axis-1 contract. Route 2 remains an operator-specific implementation.
constexpr uint32_t kFp32ExponentMask = SwigluGroupQuantAxis1::FP32_EXPONENT_MASK;
constexpr uint32_t kFp32MantissaMask = SwigluGroupQuantAxis1::FP32_MANTISSA_MASK;
constexpr uint32_t kHalfMantissa = SwigluGroupQuantAxis1::FP32_HALF_MANTISSA;
constexpr uint32_t kExponent254 = SwigluGroupQuantAxis1::E8M0_EXPONENT_BIAS_SUM;
constexpr uint32_t kExponent255 = SwigluGroupQuantAxis1::E8M0_NAN;

// ---- padded strided copies ----
template <typename T>
__aicore__ inline void CopyInPaddedRows(const GlobalTensor<T>& input, const LocalTensor<T>& local, int64_t rowStride,
                                        uint16_t rows, uint32_t validCols, uint32_t storageCols)
{
    const uint32_t localStride = SwigluGroupQuant::RoundUp<T>(storageCols);
    // Full aligned rows have no UB gaps: the existing copy helper supports
    // one strided multi-row DMA. Keep the established padding path for tails.
    const int64_t sourceGap = rowStride - validCols;
    if (validCols == localStride && sourceGap >= 0 && sourceGap <= 0xFFFFFFFFU / sizeof(T)) {
        SwigluGroupQuant::CopyIn(input, local, rows, validCols, static_cast<uint32_t>(sourceGap));
        return;
    }
    // Tail tile: zero the whole buffer first, then overwrite [0, validCols) of each
    // row with a single strided DMA. The row padding past validCols stays zero.
    const int64_t localGapBytes = static_cast<int64_t>(localStride - validCols) * static_cast<int64_t>(sizeof(T));
    const int64_t blockLenBytes = static_cast<int64_t>(validCols) * static_cast<int64_t>(sizeof(T));
    const bool stridedDma = sourceGap >= 0 && sourceGap <= 0xFFFFFFFFU / sizeof(T) && localGapBytes % 32 == 0 &&
                            blockLenBytes % 32 == 0 && localGapBytes / 32 <= 0xFFFFFFFFLL;
    if (stridedDma) {
        Duplicate<T>(local, static_cast<T>(0), rows * localStride);
        const event_t vToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(vToMte2);
        WaitFlag<HardEvent::V_MTE2>(vToMte2);
        DataCopyExtParams copyParams;
        copyParams.blockCount = rows;
        copyParams.blockLen = static_cast<uint32_t>(blockLenBytes);
        copyParams.srcStride = static_cast<uint32_t>(static_cast<int64_t>(sourceGap) * sizeof(T));
        copyParams.dstStride = static_cast<uint32_t>(localGapBytes / 32);
        copyParams.rsv = 0;
        DataCopyPadExtParams<T> padParams = {false, 0, 0, static_cast<T>(0)};
        DataCopyPad(local, input, copyParams, padParams);
        return;
    }
    if (validCols < storageCols) {
        Duplicate<T>(local, static_cast<T>(0), rows * localStride);
        const event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(eventId);
        WaitFlag<HardEvent::V_MTE2>(eventId);
    }
    for (uint16_t row = 0; row < rows; ++row) {
        SwigluGroupQuant::CopyIn(input[row * rowStride], local[row * localStride], 1, validCols);
    }
    if (validCols < storageCols) {
        const uint32_t alignedCols = SwigluGroupQuant::RoundUp<T>(validCols);
        const event_t mte2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(mte2ToS);
        WaitFlag<HardEvent::MTE2_S>(mte2ToS);
        for (uint16_t row = 0; row < rows; ++row) {
            for (uint32_t col = validCols; col < alignedCols; ++col) {
                local.SetValue(row * localStride + col, static_cast<T>(0));
            }
        }
        const event_t sToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(sToV);
        WaitFlag<HardEvent::S_V>(sToV);
        if (alignedCols < storageCols) {
            for (uint16_t row = 0; row < rows; ++row) {
                Duplicate<T>(local[row * localStride + alignedCols], static_cast<T>(0), storageCols - alignedCols);
            }
        }
    }
}

template <typename T>
__aicore__ inline void CopyOutStridedRows(const LocalTensor<T>& local, const GlobalTensor<T>& output, uint16_t rows,
                                          uint32_t validCols, uint32_t storageCols, uint32_t outputStride)
{
    DataCopyExtParams params;
    params.blockCount = rows;
    params.blockLen = validCols * sizeof(T);
    params.srcStride = (storageCols - validCols) * sizeof(T) / 32;
    params.dstStride = (outputStride - validCols) * sizeof(T);
    DataCopyPad(output, local, params);
}


} // namespace SwigluGroupQuantWithAttrs

#endif // OPS_NN_SWIGLU_GROUP_QUANT_WITH_DUAL_AXIS_COMMON_H
