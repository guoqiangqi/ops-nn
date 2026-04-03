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
 * \file kernel_operator_vec_unary_impl.h
 * \brief AscendC l311 support vector unary api.
 */
#ifndef ASCENDC_MODULE_OPERATOR_VEC_UNARY_IMPL_H
#define ASCENDC_MODULE_OPERATOR_VEC_UNARY_IMPL_H
#include "kernel_utils.h"
#include "kernel_operator_common_impl.h"
#include "kernel_struct_unary.h"

namespace AscendC {
// Macros for level-0 api with type not support
#define UNARY_VEC_NORMAL_NOT_SUPPORT(FUNC_NAME)                                                                                  \
    template <typename T, bool isSetMask = true>                                                                                 \
    __aicore__ inline void FUNC_NAME(__ubuf__ T* dst, __ubuf__ T* src, const uint64_t mask,                                      \
        const uint8_t repeatTimes, const UnaryRepeatParams& reapeatParams)                                                       \
    {                                                                                                                            \
        ASCENDC_ASSERT(false, { KERNEL_LOG(KERNEL_ERROR, "current data type is not supported!"); });                             \
    }                                                                                                                            \

#define UNARY_VEC_BITWISE_NOT_SUPPORT(FUNC_NAME)                                                                                 \
    template <typename T, bool isSetMask = true>                                                                                 \
    __aicore__ inline void FUNC_NAME(__ubuf__ T* dst, __ubuf__ T* src, const uint64_t mask[2],                                   \
        const uint8_t repeatTimes, const UnaryRepeatParams& reapeatParams)                                                       \
    {                                                                                                                            \
        ASCENDC_ASSERT(false, { KERNEL_LOG(KERNEL_ERROR, "current data type is not supported!"); });                             \
    }                                                                                                                            \

// Macros for level-2 api with type not support
#define UNARY_VEC_COUNTER_NOT_SUPPORT(FUNC_NAME)                                                                                 \
    template <typename T>                                                                                                        \
    __aicore__ inline void FUNC_NAME(__ubuf__ T* dst, __ubuf__ T* src, const int32_t& calCount)                                  \
    {                                                                                                                            \
        ASCENDC_ASSERT(false, { KERNEL_LOG(KERNEL_ERROR, "current data type is not supported!"); });                             \
    }                                                                                                                            \

// Macros for level-0 api
// for normal op
#define UNARY_VEC_NORMAL_IMPL(FUNC_NAME, OP_NAME, DATA_TYPE, REG_TYPE)                                                           \
template <typename T = DATA_TYPE, bool isSetMask = true>                                                                         \
__aicore__ inline void FUNC_NAME(__ubuf__ DATA_TYPE* dst, __ubuf__ DATA_TYPE* src, const uint64_t mask,                          \
    const uint8_t repeatTimes, const UnaryRepeatParams& repeatParams)                                                            \
{                                                                                                                                \
    __VEC_SCOPE__                                                                                                                \
    {                                                                                                                            \
        RegTensor<DATA_TYPE> vreg0;                                                                                              \
        RegTensor<DATA_TYPE> vreg1;                                                                                              \
        uint32_t sreg = (uint32_t)mask;                                                                                          \
        MaskReg preg = CreatePredicate<DATA_TYPE>(sreg);                                                                         \
        uint32_t strideConfig0 = (uint32_t)repeatParams.srcBlkStride;                                                            \
        uint32_t repeatStrideConfig0 = (uint32_t)repeatParams.srcRepStride;                                                      \
        uint32_t strideConfig1 = (uint32_t)repeatParams.dstBlkStride;                                                            \
        uint32_t repeatStrideConfig1 = (uint32_t)repeatParams.dstRepStride;                                                      \
        for (uint16_t i = 0; i < (uint16_t)repeatTimes; ++i) {                                                                   \
            DataCopy<DATA_TYPE, PostLiteral::POST_MODE_UPDATE>(vreg0, src, strideConfig0, repeatStrideConfig0, preg);            \
            OP_NAME(vreg1, vreg0, preg);                                                                                         \
            DataCopy<DATA_TYPE, PostLiteral::POST_MODE_UPDATE>(dst, vreg1, strideConfig1, repeatStrideConfig1, preg);            \
        }                                                                                                                        \
    }                                                                                                                            \
}                                                                                                                                \

// for bit-wise op
#define UNARY_VEC_BITWISE_IMPL(FUNC_NAME, OP_NAME, DATA_TYPE, REG_TYPE)                                                          \
    template <typename T = DATA_TYPE, bool isSetMask = true>                                                                     \
    __aicore__ inline void FUNC_NAME(__ubuf__ DATA_TYPE* dst, __ubuf__ DATA_TYPE* src, const uint64_t mask[2],                   \
        const uint8_t repeatTimes, const UnaryRepeatParams& repeatParams)                                                        \
    {                                                                                                                            \
        if constexpr (isSetMask) {                                                                                               \
            SetVectorMask<DATA_TYPE>(mask[1], mask[0]);                                                                          \
        }                                                                                                                        \
        __VEC_SCOPE__                                                                                                            \
        {                                                                                                                        \
            RegTensor<DATA_TYPE> vreg0;                                                                                          \
            RegTensor<DATA_TYPE> vreg1;                                                                                          \
            MaskReg preg = MovePredicate<DATA_TYPE>();                                                                           \
            uint32_t strideConfig0 = (uint32_t)repeatParams.srcBlkStride;                                                        \
            uint32_t repeatStrideConfig0 = (uint32_t)repeatParams.srcRepStride;                                                  \
            uint32_t strideConfig1 = (uint32_t)repeatParams.dstBlkStride;                                                        \
            uint32_t repeatStrideConfig1 = (uint32_t)repeatParams.dstRepStride;                                                  \
            for (uint16_t i = 0; i < (uint16_t)repeatTimes; ++i) {                                                               \
                DataCopy<DATA_TYPE, PostLiteral::POST_MODE_UPDATE>(vreg0, src, strideConfig0, repeatStrideConfig0, preg);        \
                OP_NAME(vreg1, vreg0, preg);                                                                                     \
                DataCopy<DATA_TYPE, PostLiteral::POST_MODE_UPDATE>(dst, vreg1, strideConfig1, repeatStrideConfig1, preg);        \
            }                                                                                                                    \
        }                                                                                                                        \
    }                                                                                                                            \

// for counter level-2 op
#define UNARY_VEC_COUNTER_IMPL(FUNC_NAME, OP_NAME, DATA_TYPE, REG_TYPE)                                                          \
__aicore__ inline void FUNC_NAME(__ubuf__ DATA_TYPE* dst, __ubuf__ DATA_TYPE* src, const int32_t& calCount)                      \
{                                                                                                                                \
    __VEC_SCOPE__                                                                                                                \
    {                                                                                                                            \
        RegTensor<DATA_TYPE> vreg0;                                                                                              \
        RegTensor<DATA_TYPE> vreg1;                                                                                              \
        uint32_t sreg = (uint32_t)calCount;                                                                                      \
        MaskReg preg;                                                                                                            \
        uint32_t sregLower = (uint32_t)(VECTOR_REG_WIDTH / sizeof(DATA_TYPE));                                                   \
        uint16_t repeatTimes = CeilDivision(calCount, sregLower);                                                                \
        for (uint16_t i = 0; i < (uint16_t)repeatTimes; ++i) {                                                                   \
            preg = CreatePredicate<DATA_TYPE>(sreg);                                                                             \
            DataCopy(vreg0, src, i * sregLower);                                                                                 \
            OP_NAME(vreg1, vreg0, preg);                                                                                         \
            DataCopy(dst, vreg1, i * sregLower, preg);                                                                           \
        }                                                                                                                        \
    }                                                                                                                            \
}                                                                                                                                \

/* **************************************************************************************************
 * Abs                                             *
 * ************************************************************************************************* */
// Abs::Level 0
UNARY_VEC_NORMAL_NOT_SUPPORT(AbsImpl);
UNARY_VEC_BITWISE_NOT_SUPPORT(AbsImpl);
// normal mode
UNARY_VEC_NORMAL_IMPL(AbsImpl, Abs, int8_t, vector_s8);
UNARY_VEC_NORMAL_IMPL(AbsImpl, Abs, half, vector_f16);
UNARY_VEC_NORMAL_IMPL(AbsImpl, Abs, float, vector_f32);
UNARY_VEC_NORMAL_IMPL(AbsImpl, Abs, int16_t, vector_s16);
UNARY_VEC_NORMAL_IMPL(AbsImpl, Abs, int32_t, vector_s32);
// bit mode
UNARY_VEC_BITWISE_IMPL(AbsImpl, Abs, half, vector_f16);
UNARY_VEC_BITWISE_IMPL(AbsImpl, Abs, float, vector_f32);
UNARY_VEC_BITWISE_IMPL(AbsImpl, Abs, int16_t, vector_s16);
UNARY_VEC_BITWISE_IMPL(AbsImpl, Abs, int32_t, vector_s32);
// Abs::Level 2
UNARY_VEC_COUNTER_NOT_SUPPORT(AbsImpl);
UNARY_VEC_COUNTER_IMPL(AbsImpl, Abs, int8_t, vector_s8);
UNARY_VEC_COUNTER_IMPL(AbsImpl, Abs, half, vector_f16);
UNARY_VEC_COUNTER_IMPL(AbsImpl, Abs, float, vector_f32);
UNARY_VEC_COUNTER_IMPL(AbsImpl, Abs, int16_t, vector_s16);
UNARY_VEC_COUNTER_IMPL(AbsImpl, Abs, int32_t, vector_s32);

/* **************************************************************************************************
 * Relu                                             *
 * ************************************************************************************************* */
// Relu::Level 0
UNARY_VEC_NORMAL_NOT_SUPPORT(ReluImpl);
UNARY_VEC_BITWISE_NOT_SUPPORT(ReluImpl);
// normal mode
UNARY_VEC_NORMAL_IMPL(ReluImpl, Relu, half, vector_f16);
UNARY_VEC_NORMAL_IMPL(ReluImpl, Relu, float, vector_f32);
UNARY_VEC_NORMAL_IMPL(ReluImpl, Relu, int32_t, vector_s32);
// bit mode
UNARY_VEC_BITWISE_IMPL(ReluImpl, Relu, half, vector_f16);
UNARY_VEC_BITWISE_IMPL(ReluImpl, Relu, float, vector_f32);
UNARY_VEC_BITWISE_IMPL(ReluImpl, Relu, int32_t, vector_s32);
// Relu::Level 2
UNARY_VEC_COUNTER_NOT_SUPPORT(ReluImpl);
UNARY_VEC_COUNTER_IMPL(ReluImpl, Relu, half, vector_f16);
UNARY_VEC_COUNTER_IMPL(ReluImpl, Relu, float, vector_f32);
UNARY_VEC_COUNTER_IMPL(ReluImpl, Relu, int32_t, vector_s32);

/* **************************************************************************************************
 * Exp                                             *
 * ************************************************************************************************* */
// Exp::Level 2
UNARY_VEC_COUNTER_NOT_SUPPORT(ExpImpl);
UNARY_VEC_COUNTER_IMPL(ExpImpl, Exp, half, vector_f16);
UNARY_VEC_COUNTER_IMPL(ExpImpl, Exp, float, vector_f32);

/* **************************************************************************************************
 * Sqrt                                             *
 * ************************************************************************************************* */
// Sqrt::Level 0
UNARY_VEC_NORMAL_NOT_SUPPORT(SqrtImpl);
UNARY_VEC_BITWISE_NOT_SUPPORT(SqrtImpl);
// normal mode
UNARY_VEC_NORMAL_IMPL(SqrtImpl, Sqrt, half, vector_f16);
UNARY_VEC_NORMAL_IMPL(SqrtImpl, Sqrt, float, vector_f32);
// bit mode
UNARY_VEC_BITWISE_IMPL(SqrtImpl, Sqrt, half, vector_f16);
UNARY_VEC_BITWISE_IMPL(SqrtImpl, Sqrt, float, vector_f32);
// Sqrt::Level 2
UNARY_VEC_COUNTER_NOT_SUPPORT(SqrtImpl);
UNARY_VEC_COUNTER_IMPL(SqrtImpl, Sqrt, half, vector_f16);
UNARY_VEC_COUNTER_IMPL(SqrtImpl, Sqrt, float, vector_f32);

/* **************************************************************************************************
 * Rsqrt                                             *
 * ************************************************************************************************* */
// Rsqrt::Level 0
UNARY_VEC_NORMAL_NOT_SUPPORT(RsqrtImpl);
UNARY_VEC_BITWISE_NOT_SUPPORT(RsqrtImpl);
// normal mode
UNARY_VEC_NORMAL_IMPL(RsqrtImpl, Rsqrt, half, vector_f16);
UNARY_VEC_NORMAL_IMPL(RsqrtImpl, Rsqrt, float, vector_f32);
// bit mode
UNARY_VEC_BITWISE_IMPL(RsqrtImpl, Rsqrt, half, vector_f16);
UNARY_VEC_BITWISE_IMPL(RsqrtImpl, Rsqrt, float, vector_f32);
// Rsqrt::Level 2
UNARY_VEC_COUNTER_NOT_SUPPORT(RsqrtImpl);
UNARY_VEC_COUNTER_IMPL(RsqrtImpl, Rsqrt, half, vector_f16);
UNARY_VEC_COUNTER_IMPL(RsqrtImpl, Rsqrt, float, vector_f32);

/* **************************************************************************************************
 * Rec                                             *
 * ************************************************************************************************* */
// Rec::Level 0
UNARY_VEC_NORMAL_NOT_SUPPORT(ReciprocalImpl);
UNARY_VEC_BITWISE_NOT_SUPPORT(ReciprocalImpl);
// normal mode
UNARY_VEC_NORMAL_IMPL(ReciprocalImpl, Rec, half, vector_f16);
UNARY_VEC_NORMAL_IMPL(ReciprocalImpl, Rec, float, vector_f32);
// bit mode
UNARY_VEC_BITWISE_IMPL(ReciprocalImpl, Rec, half, vector_f16);
UNARY_VEC_BITWISE_IMPL(ReciprocalImpl, Rec, float, vector_f32);
// Rec::Level 2
UNARY_VEC_COUNTER_NOT_SUPPORT(ReciprocalImpl);
UNARY_VEC_COUNTER_IMPL(ReciprocalImpl, Rec, half, vector_f16);
UNARY_VEC_COUNTER_IMPL(ReciprocalImpl, Rec, float, vector_f32);

/* **************************************************************************************************
 * Ln                                             *
 * ************************************************************************************************* */
// Ln::Level 0
UNARY_VEC_NORMAL_NOT_SUPPORT(LnImpl);
UNARY_VEC_BITWISE_NOT_SUPPORT(LnImpl);
// normal mode
UNARY_VEC_NORMAL_IMPL(LnImpl, Ln, half, vector_f16);
UNARY_VEC_NORMAL_IMPL(LnImpl, Ln, float, vector_f32);
// bit mode
UNARY_VEC_BITWISE_IMPL(LnImpl, Ln, half, vector_f16);
UNARY_VEC_BITWISE_IMPL(LnImpl, Ln, float, vector_f32);
// Ln::Level 2
UNARY_VEC_COUNTER_NOT_SUPPORT(LnImpl);
UNARY_VEC_COUNTER_IMPL(LnImpl, Ln, half, vector_f16);
UNARY_VEC_COUNTER_IMPL(LnImpl, Ln, float, vector_f32);

/* **************************************************************************************************
 * Not                                             *
 * ************************************************************************************************* */
// Not::Level 0
UNARY_VEC_NORMAL_NOT_SUPPORT(NotImpl);
UNARY_VEC_BITWISE_NOT_SUPPORT(NotImpl);
// normal mode
UNARY_VEC_NORMAL_IMPL(NotImpl, Not, uint8_t, vector_u8)
UNARY_VEC_NORMAL_IMPL(NotImpl, Not, int8_t, vector_s8)
UNARY_VEC_NORMAL_IMPL(NotImpl, Not, uint16_t, vector_u16);
UNARY_VEC_NORMAL_IMPL(NotImpl, Not, int16_t, vector_s16);
UNARY_VEC_NORMAL_IMPL(NotImpl, Not, half, vector_f16);
UNARY_VEC_NORMAL_IMPL(NotImpl, Not, float, vector_f32);
UNARY_VEC_NORMAL_IMPL(NotImpl, Not, uint32_t, vector_u32);
UNARY_VEC_NORMAL_IMPL(NotImpl, Not, int32_t, vector_s32);
// bit mode
UNARY_VEC_BITWISE_IMPL(NotImpl, Not, uint16_t, vector_u16);
UNARY_VEC_BITWISE_IMPL(NotImpl, Not, int16_t, vector_s16);
UNARY_VEC_BITWISE_IMPL(NotImpl, Not, half, vector_f16);
UNARY_VEC_BITWISE_IMPL(NotImpl, Not, float, vector_f32);
UNARY_VEC_BITWISE_IMPL(NotImpl, Not, uint32_t, vector_u32);
UNARY_VEC_BITWISE_IMPL(NotImpl, Not, int32_t, vector_s32);
// Not::Level 2
UNARY_VEC_COUNTER_NOT_SUPPORT(NotImpl);
UNARY_VEC_COUNTER_IMPL(NotImpl, Not, uint8_t, vector_u8);
UNARY_VEC_COUNTER_IMPL(NotImpl, Not, int8_t, vector_s8);
UNARY_VEC_COUNTER_IMPL(NotImpl, Not, uint16_t, vector_u16);
UNARY_VEC_COUNTER_IMPL(NotImpl, Not, int16_t, vector_s16);
UNARY_VEC_COUNTER_IMPL(NotImpl, Not, half, vector_f16);
UNARY_VEC_COUNTER_IMPL(NotImpl, Not, float, vector_f32);
UNARY_VEC_COUNTER_IMPL(NotImpl, Not, uint32_t, vector_u32);
UNARY_VEC_COUNTER_IMPL(NotImpl, Not, int32_t, vector_s32);

namespace Internal {
template <auto func, bool isSetMask, bool isMaskBitMode, bool isNormalMode, typename T>
__aicore__ inline void VecUnaryLevel0VFImpl(__ubuf__ T *dst, __ubuf__ T *src, const uint64_t maskArray[],
    const uint64_t maskCount, const uint8_t repeatTimes, const UnaryRepeatParams &repeatParams,
    __ubuf__ uint64_t *maskBuf)
{
    uint32_t count = VecMicroGetCount<isSetMask, isNormalMode, isMaskBitMode>(maskArray, maskCount, maskBuf);
    uint16_t newRepeatTimes = 0;
    newRepeatTimes = VecMicroGetRepeatTimes<T, isNormalMode>(count, repeatTimes);
    MicroAPI::MaskReg maskReg;
    if constexpr (isNormalMode) {
        maskReg = VecMicroGetMaskReg<T, isSetMask, isNormalMode, isMaskBitMode>(maskBuf, count);
    }
    constexpr uint8_t ElePerBlkT = GetDataBlockSizeInBytes() / sizeof(T);
    for (uint16_t index = 0; index < newRepeatTimes; ++index) {
        if constexpr (!isNormalMode) {
            maskReg = VecMicroGetMaskReg<T, isSetMask, isNormalMode, isMaskBitMode>(maskBuf, count);
        }
        MicroAPI::RegTensor<T> dstVreg;
        MicroAPI::RegTensor<T> srcVreg;
        MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();
        MicroAPI::DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(srcVreg,
            src + index * repeatParams.srcRepStride * ElePerBlkT, repeatParams.srcBlkStride, maskReg);
        func(dstVreg, srcVreg, maskReg);
        MicroAPI::DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
            dst + index * repeatParams.dstRepStride * ElePerBlkT, dstVreg, repeatParams.dstBlkStride, maskReg);
    }
}

template <auto func, bool isSetMask, bool isMaskBitMode, typename T>
__aicore__ inline void VecUnaryLevel0Template(__ubuf__ T *dst, __ubuf__ T *src, const uint64_t maskArray[],
    const uint64_t maskCount, const uint8_t repeatTimes, const UnaryRepeatParams &repeatParams)
{
    if constexpr (isMaskBitMode) {
        ASCENDC_ASSERT(maskCount == 0, "maskCount must be 0 when isMaskBitMode is true.");
    } else {
        ASCENDC_ASSERT(maskArray == nullptr, "maskArray must be nullptr when isMaskBitMode is false.");
    }
    __ubuf__ uint64_t *maskBuf = nullptr;

    if (Internal::IsCounterMode()) {
        if constexpr (!isSetMask) {
            maskBuf = AscendCUtils::GetTemporaryBufferAddr<uint64_t>(TMP_UB_OFFSET, 2); // maskReg 256bit PK-> 128bit
        }
        VF_CALL<VecUnaryLevel0VFImpl<func, isSetMask, isMaskBitMode, false, T>>(dst, src, maskArray, maskCount,
            repeatTimes, repeatParams, maskBuf);
        if constexpr (!isSetMask) {
            AscendCUtils::FreeTemporaryBuffer<uint64_t>(maskBuf);
        }
    } else {
        if constexpr (isMaskBitMode) {
            if constexpr (SupportBytes<T, 1>()) {
                ASCENDC_ASSERT(isSetMask, "mask must be set when sizeof(T) is 1.");
                auto eventIDV2S = GetTPipePtr()->FetchEventID(HardEvent::V_S);
                SetFlag<HardEvent::V_S>(eventIDV2S);
                WaitFlag<HardEvent::V_S>(eventIDV2S);
                maskBuf = AscendCUtils::GetTemporaryBufferAddr<uint64_t>(TMP_UB_OFFSET, 4);
                maskBuf[0] = maskArray[0];
                maskBuf[1] = maskArray[1];
                maskBuf[2] = maskArray[2];
                maskBuf[3] = maskArray[3];
                auto eventIDS2V = GetTPipePtr()->FetchEventID(HardEvent::S_V);
                SetFlag<HardEvent::S_V>(eventIDS2V);
                WaitFlag<HardEvent::S_V>(eventIDS2V);
            } else if constexpr (isSetMask) {
                SetVectorMask<T>(maskArray[1], maskArray[0]); // set mask to SPR.MASK, movp in VF
            }
        }
        // when isSetMask is false, normal mode, maskBuf = nullptr, not support B8
        VF_CALL<VecUnaryLevel0VFImpl<func, isSetMask, isMaskBitMode, true, T>>(dst, src, maskArray, maskCount,
            repeatTimes, repeatParams, maskBuf);
        if constexpr (isMaskBitMode && SupportBytes<T, 1>()) {
            AscendC::AscendCUtils::FreeTemporaryBuffer<uint64_t>(maskBuf);
        }
    }
}
} // namespace Internal

/* **************************************************************************************************
 * Exp                                             *
 * ************************************************************************************************* */
// Exp::Level 0
// bit mode
template <typename T, bool isSetMask = true>
__aicore__ inline void ExpImpl(__ubuf__ T *dst, __ubuf__ T *src, const uint64_t mask[], const uint8_t repeatTimes,
    const UnaryRepeatParams &repeatParams)
{
    static_assert((SupportType<T, half, float>()), "current data type is not supported on current device!");
    constexpr auto func = MicroAPI::Exp<T, MicroAPI::MaskMergeMode::ZEROING, MicroAPI::RegTensor<T>>;
    Internal::VecUnaryLevel0Template<func, isSetMask, true>(dst, src, mask, 0, repeatTimes, repeatParams);
}
// normal mode
template <typename T, bool isSetMask = true>
__aicore__ inline void ExpImpl(__ubuf__ T *dst, __ubuf__ T *src, const uint64_t mask, const uint8_t repeatTimes,
    const UnaryRepeatParams &repeatParams)
{
    static_assert((SupportType<T, half, float>()), "current data type is not supported on current device!");
    constexpr auto func = MicroAPI::Exp<T, MicroAPI::MaskMergeMode::ZEROING, MicroAPI::RegTensor<T>>;
    Internal::VecUnaryLevel0Template<func, isSetMask, false>(dst, src, nullptr, mask, repeatTimes, repeatParams);
}

}
#endif // ASCENDC_MODULE_OPERATOR_VEC_UNARY_IMPL_H