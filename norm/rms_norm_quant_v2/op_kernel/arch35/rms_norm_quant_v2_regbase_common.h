/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rms_norm_quant_v2_regbase_common.h
 * \brief
 */
#ifndef RMS_NORM_QUANT_V2_REGBASE_COMMON_H_
#define RMS_NORM_QUANT_V2_REGBASE_COMMON_H_

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "../../norm_common/reduce_common_regbase.h"
#include "../../rms_norm/arch35/rms_norm_regbase_common.h"
#include "rms_norm_quant_v2_tiling_data.h"

#ifndef FLOAT_OVERFLOW_MODE_CTRL
#define FLOAT_OVERFLOW_MODE_CTRL 60
#endif

namespace RmsNormQuantV2 {
using namespace AscendC;
using namespace AscendC::Reg;
using namespace NormCommon;
using namespace NormCommon::NormCommonRegbase;
using RmsNorm::castTraitFp322Fp8;
using RmsNorm::castTraitFp322Hifp8;
using RmsNorm::GetOverflowMode;
using RmsNorm::SetOverflowMode;

constexpr int64_t ALIGN_512_FACTOR = 512;
constexpr int64_t BLOCK_SIZE = platform::GetUbBlockSize();
constexpr int64_t ALIGN_32_FACTOR = BLOCK_SIZE;
constexpr static uint32_t VL_FP32 = platform::GetVRegSize() / sizeof(float);
constexpr static uint32_t BLK_B32 = BLOCK_SIZE / sizeof(float);

constexpr int64_t B32_BLOCK_NUM = BLOCK_SIZE / sizeof(float);
constexpr int64_t B8_BLOCK_NUM = BLOCK_SIZE / sizeof(int8_t);
constexpr int32_t CONST_FACTOR_2 = 2;
constexpr uint32_t SUM_COUNT = 2;

constexpr int32_t NUM_ZERO = 0;
constexpr int32_t NUM_ONE = 1;
constexpr int32_t NUM_TWO = 2;
constexpr int32_t NUM_THREE = 3;
constexpr int32_t NUM_FOUR = 4;

constexpr int32_t VL_SIZE = GetVRegSize();
constexpr int32_t V_LENGTH = (VL_SIZE / sizeof(float));

static constexpr uint32_t DOUBLE_BUFFER_NUM = 2;
constexpr int64_t AR_RECOMPUTE_SUM_BUFFER_BYTES = BLOCK_SIZE;
constexpr int64_t AR_RECOMPUTE_SUM_LEN = AR_RECOMPUTE_SUM_BUFFER_BYTES / sizeof(float);

constexpr AscendC::Reg::CastTrait castTraitF162F32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr AscendC::Reg::CastTrait castTraitF322F16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr AscendC::Reg::CastTrait castTraitI82F16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr AscendC::Reg::CastTrait castTraitI322F16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr AscendC::Reg::CastTrait castTraitFp322Int32 = {
    AscendC::Reg::RegLayout::UNKNOWN,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};
constexpr AscendC::Reg::CastTrait castTraitInt322Fp32 = {
    AscendC::Reg::RegLayout::UNKNOWN,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};
constexpr AscendC::Reg::CastTrait castTraitFp322Fp16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ODD,
};
constexpr AscendC::Reg::CastTrait castTraitFp162Int8 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

__aicore__ inline int64_t GetCacheId(const int64_t idx)
{
    return AscendC::ScalarGetCountOfValue<1>(idx ^ (idx + NUM_ONE)) - NUM_ONE;
}

template <typename T_IN>
__aicore__ inline void LoadScalarForDtypeTIn(__ubuf__ T_IN* src, RegTensor<float>& dst, MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T_IN, float>::value) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dst, src + offset);
    } else if constexpr (IsSameType<T_IN, int8_t>::value) {
        RegTensor<T_IN> xIn;
        RegTensor<half> xInTmp;
        LoadAlign<T_IN, LoadDist::DIST_BRC_B8>(xIn, src + offset);
        Cast<half, T_IN, castTraitI82F16>(xInTmp, xIn, preg);
        Cast<float, half, castTraitF162F32>(dst, xInTmp, preg);
    } else if constexpr (IsSameType<T_IN, int32_t>::value) {
        RegTensor<T_IN> xIn;
        LoadAlign<int32_t, LoadDist::DIST_BRC_B32>(xIn, src + offset);
        Cast<float, T_IN, castTraitInt322Fp32>(dst, xIn, preg);
    } else {
        RegTensor<T_IN> xIn;
        LoadAlign<T_IN, LoadDist::DIST_BRC_B16>(xIn, src + offset);
        Cast<float, T_IN, castTraitF162F32>(dst, xIn, preg);
    }
}

template <typename T_IN>
__aicore__ inline void LoadTensorForDtypeTIn(__ubuf__ T_IN* src, RegTensor<float>& dst, MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T_IN, float>::value) {
        LoadAlign<float, LoadDist::DIST_NORM>(dst, src + offset);
    } else if constexpr (IsSameType<T_IN, int8_t>::value) {
        RegTensor<T_IN> xIn;
        RegTensor<half> xInTmp;
        LoadAlign<T_IN, LoadDist::DIST_UNPACK4_B8>(xIn, src + offset);
        Cast<half, T_IN, castTraitI82F16>(xInTmp, xIn, preg);
        Cast<float, half, castTraitF162F32>(dst, xInTmp, preg);
    } else if constexpr (IsSameType<T_IN, int32_t>::value) {
        RegTensor<T_IN> xIn;
        LoadAlign<int32_t, LoadDist::DIST_NORM>(xIn, src + offset);
        Cast<float, T_IN, castTraitInt322Fp32>(dst, xIn, preg);
    } else {
        RegTensor<T_IN> xIn;
        LoadAlign<T_IN, LoadDist::DIST_UNPACK_B16>(xIn, src + offset);
        Cast<float, T_IN, castTraitF162F32>(dst, xIn, preg);
    }
}

// Exceptional rows only. Each partial represents mean(x^2) * 2^-130, so even
// FLT_MAX inputs fit. Include the row length before squaring, not after summation.
constexpr float WIDE_RMS_SCALE = 0x1p-65f;
// For scaledRms = rms * 2^-65, rstd = 2^-65 / scaledRms. Below 2^-126,
// the FP32 result is an integer mantissa in units of 2^-149.
constexpr float SCALED_RMS_AT_MIN_NORMAL_RSTD = 0x1p61f; // 2^-65 / 2^-126
constexpr float RSTD_MANTISSA_NUMERATOR = 0x1p84f;       // 2^-65 / 2^-149
constexpr uint32_t FP32_MIN_NORMAL_BITS = 0x00800000U;
// Both factors are normal; their product is one FP32 subnormal unit (2^-149).
constexpr float RSTD_MANTISSA_FACTOR = 0x1p-85f;
constexpr float RSTD_REMAINING_FACTOR = 0x1p-64f;

template <typename T, bool APPEND = false>
__aicore__ inline void WideSquareSum(LocalTensor<T> x, LocalTensor<float> partial, uint32_t n, float avg)
{
    __ubuf__ T* src = (__ubuf__ T*)x.GetPhyAddr();
    __ubuf__ float* dst = (__ubuf__ float*)partial.GetPhyAddr();
    const uint16_t groups = n / VL_FP32;
    const uint16_t tail = n % VL_FP32;
    __VEC_SCOPE__
    {
        RegTensor<float> value, weight, total, group;
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg one = CreateMask<float, MaskPattern::VL1>();
        Duplicate(weight, avg, all);
        Sqrt(weight, weight, all);
        Muls(weight, weight, WIDE_RMS_SCALE, all);
        if constexpr (APPEND) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(total, dst);
        } else {
            Duplicate(total, 0.0f, one);
        }
        for (uint16_t i = 0; i < groups; ++i) {
            LoadTensorForDtypeTIn(src, value, all, i * VL_FP32);
            Mul(value, value, weight, all);
            Mul(value, value, value, all);
            ReduceSum(group, value, all);
            Add(total, total, group, one);
        }
        for (uint16_t i = 0; i < tail; ++i) {
            LoadScalarForDtypeTIn(src, value, one, groups * VL_FP32 + i);
            Mul(value, value, weight, one);
            Mula(total, value, value, one);
        }
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dst, total, one);
    }
}

__aicore__ inline void FinishWideRstd(LocalTensor<float> partial, LocalTensor<float> out, float eps)
{
    __ubuf__ float* src = (__ubuf__ float*)partial.GetPhyAddr();
    __ubuf__ float* dst = (__ubuf__ float*)out.GetPhyAddr();
    __VEC_SCOPE__
    {
        RegTensor<float> value, scale, result;
        RegTensor<int32_t> mantissa;
        MaskReg tiny;
        MaskReg one = CreateMask<float, MaskPattern::VL1>();
        LoadAlign<float, LoadDist::DIST_BRC_B32>(value, src);
        Adds(value, value, (eps * WIDE_RMS_SCALE) * WIDE_RMS_SCALE, one);
        Sqrt(value, value, one);
        Duplicate(scale, WIDE_RMS_SCALE, one);
        Div(result, scale, value, one);
        // A finite normal x can give a subnormal rstd. Round its mantissa in units
        // of 2^-149 without asking an FP32 arithmetic instruction to retain it.
        CompareScalar<float, CMPMODE::GT>(tiny, value, SCALED_RMS_AT_MIN_NORMAL_RSTD, one);
        Duplicate(scale, RSTD_MANTISSA_NUMERATOR, tiny);
        Div(scale, scale, value, tiny);
        Cast<int32_t, float, castTraitFp322Int32>(mantissa, scale, tiny);
        Select((RegTensor<int32_t>&)result, mantissa, (RegTensor<int32_t>&)result, tiny);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dst, result, one);
    }
}

// Split a subnormal rstd into two normal factors when normalizing x. This uses
// the same rounded FP32 statistic as the public output, even in default FTZ mode.
__aicore__ inline void SplitWideRstd(RegTensor<float>& rstd, RegTensor<float>& factor)
{
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    MaskReg tiny;
    RegTensor<float> scaled, low;
    CompareScalar<uint32_t, CMPMODE::LT>(tiny, (RegTensor<uint32_t>&)rstd, FP32_MIN_NORMAL_BITS, all);
    Cast<float, int32_t, castTraitInt322Fp32>(scaled, (RegTensor<int32_t>&)rstd, tiny);
    Muls(scaled, scaled, RSTD_MANTISSA_FACTOR, tiny);
    Select(rstd, scaled, rstd, tiny);
    Duplicate(low, RSTD_REMAINING_FACTOR, all);
    Duplicate(factor, 1.0f, all);
    Select(factor, low, factor, tiny);
}

template <typename T>
__aicore__ inline bool NeedsWideRstdCheck(float eps)
{
    // FP16 squares cannot overflow the reduction for an addressable row.
    return !IsSameType<T, half>::value || eps >= 0x1p126f;
}

__aicore__ inline void WaitForRstdValues()
{
    auto id = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(id);
    WaitFlag<HardEvent::V_S>(id);
}

template <typename T_OUT>
__aicore__ inline void StoreTensorForDtypeTOut(__ubuf__ T_OUT* dst, RegTensor<float>& xRegFp32, MaskReg& preg,
                                               MaskReg& mask4Int4, uint32_t offset)
{
    if constexpr (IsSameType<T_OUT, int8_t>::value) {
        RegTensor<T_OUT> xOut;
        RegTensor<half> xRegFp16;
        Cast<half, float, castTraitFp322Fp16>(xRegFp16, xRegFp32, preg);
        Cast<int8_t, half, castTraitFp162Int8>(xOut, xRegFp16, preg);
        StoreAlign<T_OUT, StoreDist::DIST_PACK4_B32>(dst + offset, xOut, preg);
    } else if constexpr (IsSameType<T_OUT, uint8_t>::value) {
        RegTensor<half> xRegFp16;
        RegTensor<uint16_t> xUint16;
        RegTensor<uint8_t> xUint8;
        Cast<half, float, castTraitFp322Fp16>(xRegFp16, xRegFp32, preg);
        Pack(xUint16, (RegTensor<uint32_t>&)xRegFp16);
        Cast<int4x2_t, half, castTraitFp162Int8>((RegTensor<int4x2_t>&)xUint8, (RegTensor<half>&)xUint16, preg);
        StoreAlign<uint8_t, StoreDist::DIST_PACK4_B32>(dst + offset / 2, xUint8, mask4Int4);
    } else if constexpr (IsSameType<T_OUT, fp8_e4m3fn_t>::value || IsSameType<T_OUT, fp8_e5m2_t>::value) {
        RegTensor<T_OUT> xOut;
        Cast<T_OUT, float, castTraitFp322Fp8>(xOut, xRegFp32, preg);
        StoreAlign<T_OUT, StoreDist::DIST_PACK4_B32>(dst + offset, xOut, preg);
    } else if constexpr (IsSameType<T_OUT, hifloat8_t>::value) {
        RegTensor<T_OUT> xOut;
        Cast<T_OUT, float, castTraitFp322Hifp8>(xOut, xRegFp32, preg);
        StoreAlign<T_OUT, StoreDist::DIST_PACK4_B32>(dst + offset, xOut, preg);
    }
}
} // namespace RmsNormQuantV2
#endif // RMS_NORM_QUANT_V2_REGBASE_COMMON_H_
