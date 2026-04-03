/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file kernel_scalar_convert.h
 * \brief
 */
#ifndef ASCENDC_SCALAR_CONVERT_H
#define ASCENDC_SCALAR_CONVERT_H
#include "kernel_type_conversion_utils.h"

namespace AscendC {
#if defined(__NPU_ARCH__) && ((((__NPU_ARCH__ == 2201) || (__NPU_ARCH__ == 3002) ||                      \
      defined(__DAV_C310__) || defined(__DAV_310R6__))) ||                     \
    (__NPU_ARCH__ == 5102))
#if defined(__DAV_C310__) || defined(__DAV_310R6__) || (__NPU_ARCH__ == 5102)
__aicore__ inline bfloat16_t ToBfloat16(const float& fVal)
{
    constexpr uint32_t fp32SignIdx = 31;
    constexpr uint32_t fp32ManLen = 23;
    constexpr int16_t bf16ExpMask = 0x7F80;
    constexpr uint16_t bf16AbsMax = 0x7FFFu;
    constexpr uint16_t bf16ManHideBit = 0x0080u;
    constexpr uint32_t bf16ManLen = 7;
    constexpr int16_t bf16MaxMan = 0x07F;
    constexpr int8_t bf16ManMask = 0x7F;
    constexpr uint16_t bf16MaxExp = 0xFFu;
    constexpr uint32_t fp32ManHideBit = 0x00800000u;
    constexpr uint8_t bf16SignIndex = 15;

    float fpVal = fVal;
    uint32_t u32Val = AscendC::GetScalarBitcodeValue<float, uint32_t>(fpVal); // 1:8:23bit sign:exp:man
    uint16_t u16Num = 0;
    uint16_t sign = (u32Val >> fp32SignIdx) & 1;
    if (IsFp32Inf(u32Val)) {
        u16Num = (bf16ExpMask | (sign << bf16SignIndex));
        return GetScalarBitcodeValue<uint16_t, bfloat16_t>(u16Num);
    }

    if (IsFp32Nan(u32Val)) {
        u16Num = bf16AbsMax;
        return GetScalarBitcodeValue<uint16_t, bfloat16_t>(u16Num);
    }
    uint32_t expFp = ((u32Val) & FP32_EXP_PART_MASK) >> fp32ManLen;
    uint32_t manFp = (u32Val & FP32_MAN_PART_MASK); // 23 bit mantissa dont't need to care about denormal
    manFp = (manFp | fp32ManHideBit);

    constexpr uint32_t mLenDelta = fp32ManLen - bf16ManLen;
    uint16_t eRet = static_cast<uint16_t>(expFp);
    uint16_t mRet = static_cast<uint16_t>(manFp >> mLenDelta);

    bool needRound = IsBf16NeedRound(manFp);
    if (needRound) {
        if ((eRet == (bf16MaxExp - 1)) && ((mRet & bf16ManMask) == bf16MaxMan)) {
            u16Num = (bf16ExpMask | (sign << bf16SignIndex));
            return GetScalarBitcodeValue<uint16_t, bfloat16_t>(u16Num);
        }
        ++mRet;
    }

    if (mRet > (bf16ManHideBit | bf16ManMask)) {
        ++eRet;
    }
    u16Num = ((sign) << bf16SignIndex) | ((eRet) << bf16ManLen) | ((mRet) & bf16MaxMan);
    return GetScalarBitcodeValue<uint16_t, bfloat16_t>(u16Num);
}

template <typename T>
__aicore__ inline float ToFloat(const T& bVal)
{
    static_assert(SupportType<T, bfloat16_t, hifloat8_t, fp8_e5m2_t, fp8_e4m3fn_t, fp4x2_e1m2_t, fp4x2_e2m1_t>(),
        "ToFloat only support bfloat16_t/hifloat8_t/fp8_e5m2_t/fp8_e4m3fn_t/fp4x2_e1m2_t/fp4x2_e2m1_t data type on current device!");
    uint8_t uiNum;
    uint32_t result;
    float fNum;

    if constexpr (IsSameType<T, bfloat16_t>::value) {
        fNum = FPTranslation::Bf16ToFp32(bVal);
    } else if constexpr (IsSameType<T, hifloat8_t>::value) {
        uiNum = GetScalarBitcodeValue<hifloat8_t, uint8_t>(bVal);
        result = FPTranslation::Hif8ToFp32(uiNum);
        return GetScalarBitcodeValue<uint32_t, float>(result);
    } else if constexpr (IsSameType<T, fp8_e5m2_t>::value) {
        uiNum = GetScalarBitcodeValue<fp8_e5m2_t, uint8_t>(bVal);
        result  = FPTranslation::Fp8e5m2ToFp32(uiNum);
        return GetScalarBitcodeValue<uint32_t, float>(result);
    } else if constexpr (IsSameType<T, fp8_e4m3fn_t>::value) {
        uiNum = GetScalarBitcodeValue<fp8_e4m3fn_t, uint8_t>(bVal);
        result = FPTranslation::Fp8e4m3ToFp32(uiNum);
        return GetScalarBitcodeValue<uint32_t, float>(result);
    } else if constexpr (IsSameType<T, fp4x2_e1m2_t>::value) {
        uiNum = GetScalarBitcodeValue<fp4x2_e1m2_t, uint8_t>(bVal);
        bfloat16_t bf16Val = FPTranslation::Fp4e1m2ToBfloat(uiNum);
        return FPTranslation::Bf16ToFp32(bf16Val);
    } else {
        uiNum = GetScalarBitcodeValue<T, uint8_t>(bVal);
        bfloat16_t bf16Val = FPTranslation::Fp4e2m1ToBfloat(uiNum);
        return FPTranslation::Bf16ToFp32(bf16Val);
    }
    return fNum;
}
#else
__aicore__ inline bfloat16_t ToBfloat16(const float& fVal)
{
    float fNum = fVal;
    union ToBfloat16Union {
        __aicore__ ToBfloat16Union() {}
        uint16_t val;
        bfloat16_t bNum;
    } bf16Union;
    union FloattoInt32Union {
        __aicore__ FloattoInt32Union() {}
        float ftmp;
        uint32_t uret;
    } int32Union;
    int32Union.ftmp = fNum;
    bf16Union.val = int32Union.uret >> BF16_TO_FP32_MAN_LEN;
    return bf16Union.bNum;
}

__aicore__ inline float ToFloat(const bfloat16_t& bVal)
{
    bfloat16_t bNum = bVal;
    union ToFloatUnion {
        __aicore__ ToFloatUnion() {}
        uint32_t val;
        float fNum;
    } floatUnion;
    union ToUint16Union {
        __aicore__ ToUint16Union() {}
        bfloat16_t uret;
        uint16_t num;
    } u16Union;
    u16Union.uret = bNum;
    floatUnion.val = u16Union.num << BF16_TO_FP32_MAN_LEN;
    return floatUnion.fNum;
}
#endif
#endif
} // namespace AscendC
#endif // ASCENDC_SCALAR_CONVERT_H