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
 * \file kernel_scalar.h
 * \brief
 */
#ifndef ASCENDC_KERNEL_SCALAR_IMPL_H
#define ASCENDC_KERNEL_SCALAR_IMPL_H

namespace AscendC {
template <int countValue>
__aicore__ inline int64_t ScalarGetCountOfValueImpl(uint64_t valueIn)
{
    if constexpr (countValue == 1) {
        return bcnt1(valueIn);
    } else if constexpr (countValue == 0) {
        return bcnt0(valueIn);
    } else {
        static_assert(((countValue == 0) || (countValue == 1)) && "countValue must be 1 or 0");
        return 0;
    }
}

__aicore__ inline int64_t ScalarCountLeadingZeroImpl(uint64_t valueIn)
{
    return clz(valueIn);
}

#if defined(__DAV_C310__) || defined(__DAV_310R6__) || (__NPU_ARCH__ == 5102)
__aicore__ inline uint64_t GetUintDivMagic(uint64_t dividend,  uint64_t divisor)
{
    uint64_t quotient = 0;
    uint64_t remainder = dividend;
    uint64_t borrow = 0;

    // handle low 64 bit
    for (int i = 0; i < ConstantsInternal::BIT_64_LEN; i++) {
        quotient <<= 1;
        borrow = (remainder & ConstantsInternal::UINT_64_HIGHEST_BIT_MASK) > 0 ? 1 : 0;
        remainder = (remainder << 1);

        if (borrow == 1) {
            remainder = ConstantsInternal::UINT_64_MAX - divisor + 1 + remainder;
            quotient |= 1;
        } else if (remainder >= divisor) {
            remainder -= divisor;
            quotient |= 1;
        }
    }

    return quotient + 1;
}

template <typename T>
__aicore__ inline void GetUintDivMagicAndShiftImpl(T& magic, T& shift, T divisor)
{
    static_assert(SupportType<T, uint32_t, uint64_t>(), "Input type T only supports uint32_t, uint64_t.");

    int64_t pos = ConstantsInternal::BIT_64_LEN - ScalarCountLeadingZeroImpl(divisor);
    int64_t cnt1 = ScalarGetCountOfValueImpl<1>(divisor);
    shift = cnt1 == 1 ? pos - 1 : pos;

    if constexpr (std::is_same<T, uint32_t>::value) {
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
        ASCENDC_ASSERT(divisor <= ConstantsInternal::INT_32_MAX && divisor > 0, { KERNEL_LOG(KERNEL_ERROR, "divisor must not be greater than INT32_MAX"); });
#endif
        magic = (1l << ConstantsInternal::BIT_32_LEN) * ((1l << shift) - divisor) / divisor + 1;
    } else if constexpr (std::is_same<T, uint64_t>::value) {
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
        ASCENDC_ASSERT(divisor <= ConstantsInternal::INT_64_MAX && divisor > 0, { KERNEL_LOG(KERNEL_ERROR, "divisor must not be greater than INT_64_MAX"); });
#endif
        uint64_t dividend = 0;
        if (shift < ConstantsInternal::BIT_64_LEN) {
            dividend = (1l << shift) - divisor;
        } else if (shift == ConstantsInternal::BIT_64_LEN) {
            // divisor must be greater than 0, so will not overflow
            dividend = ConstantsInternal::UINT_64_MAX - divisor + 1;
        } else {
            KERNEL_LOG(KERNEL_ERROR, "Shift must be in [0, 64].");
            return;
        }
        magic = GetUintDivMagic(dividend, divisor);
    }
}
#endif

__aicore__ inline int64_t CountBitsCntSameAsSignBitImpl(int64_t valueIn)
{
    return sflbits(valueIn);
}

template <int countValue>
__aicore__ inline int64_t ScalarGetSFFValueImpl(uint64_t valueIn)
{
    if constexpr (countValue == 1) {
        return sff1(valueIn);
    } else if constexpr (countValue == 0) {
        return sff0(valueIn);
    } else {
        static_assert(((countValue == 0) || (countValue == 1)) && "countValue must be 1 or 0");
        return 0;
    }
}

#if __NPU_ARCH__ == 2201 || defined(__DAV_C310__) || defined(__DAV_310R6__) || (__NPU_ARCH__ == 5102)
template <typename T>
__aicore__ inline void WriteGmByPassDCacheImpl(__gm__ T* addr, T value)
{
    static_assert(SupportType<T, int8_t, uint8_t, int16_t, uint16_t, int32_t, uint32_t, int64_t, uint64_t>(),
                  "WriteGmByPassDCache only support int8_t/uint8_t/int16_t/uint16_t/int32_t/uint32_t/int64_t/uint64_t "
                  "data type on current device!");

    if constexpr (SupportBytes<T, 8>()) {
        st_dev(*(reinterpret_cast<uint64_t*>(&value)), reinterpret_cast<__gm__ uint64_t*>(addr), 0);
    } else if constexpr (SupportBytes<T, 4>()) {
        st_dev(*(reinterpret_cast<uint32_t*>(&value)), reinterpret_cast<__gm__ uint32_t*>(addr), 0);
    } else if constexpr (SupportBytes<T, 2>()) {
        st_dev(*(reinterpret_cast<uint16_t*>(&value)), reinterpret_cast<__gm__ uint16_t*>(addr), 0);
    } else {
        st_dev(*(reinterpret_cast<uint8_t*>(&value)), reinterpret_cast<__gm__ uint8_t*>(addr), 0);
    }
}

template <typename T>
__aicore__ inline T ReadGmByPassDCacheImpl(__gm__ T* addr)
{
    static_assert(SupportType<T, int8_t, uint8_t, int16_t, uint16_t, int32_t, uint32_t, int64_t, uint64_t>(),
                  "ReadGmByPassDCache only support int8_t/uint8_t/int16_t/uint16_t/int32_t/uint32_t/int64_t/uint64_t "
                  "data type on current device!");

    if constexpr (SupportBytes<T, 8>()) {
        return ld_dev(reinterpret_cast<__gm__ uint64_t*>(addr), 0);
    } else if constexpr (SupportBytes<T, 4>()) {
        return ld_dev(reinterpret_cast<__gm__ uint32_t*>(addr), 0);
    } else if constexpr (SupportBytes<T, 2>()) {
        return ld_dev(reinterpret_cast<__gm__ uint16_t*>(addr), 0);
    } else {
        return ld_dev(reinterpret_cast<__gm__ uint8_t*>(addr), 0);
    }
}
#endif

template <RoundMode roundMode>
__aicore__ inline half ScalarCastF322F16Impl(float valueIn)
{
    switch (roundMode) {
        case RoundMode::CAST_ODD:
            return conv_f322f16o(valueIn);
        default:
            ASCENDC_ASSERT(
                (false), { KERNEL_LOG(KERNEL_ERROR, "illegal input cast mode %d", static_cast<int32_t>(roundMode)); });
            return 0;
    }
}

template <RoundMode roundMode>
__aicore__ inline int32_t ScalarCastF322S32Impl(float valueIn)
{
    switch (roundMode) {
        case RoundMode::CAST_ROUND:
            return conv_f322s32a(valueIn);
        case RoundMode::CAST_CEIL:
            return conv_f322s32c(valueIn);
        case RoundMode::CAST_FLOOR:
            return conv_f322s32f(valueIn);
        case RoundMode::CAST_RINT:
            return conv_f322s32r(valueIn);
        default:
            ASCENDC_ASSERT(
                (false), { KERNEL_LOG(KERNEL_ERROR, "illegal input cast mode %d", static_cast<int32_t>(roundMode)); });
            return 0;
    }
}

template <typename srcT, typename dstT, RoundMode roundMode>
__aicore__ inline dstT ScalarCastImpl(srcT valueIn)
{
#if (defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 2201) ||                        \
    (__NPU_ARCH__ == 2002) || (__NPU_ARCH__ == 5102) ||                        \
    (__NPU_ARCH__ == 2103) || (__NPU_ARCH__ == 3103) ||                        \
    (__NPU_ARCH__ == 3113) || (__NPU_ARCH__ == 5101))) ||                      \
    defined(__DAV_C310__) || defined(__DAV_310R6__)
    if constexpr (std::is_same<dstT, half>::value) {
        return ScalarCastF322F16Impl<roundMode>(valueIn);
    } else if constexpr (std::is_same<dstT, int32_t>::value) {
        return ScalarCastF322S32Impl<roundMode>(valueIn);
    } else {
        static_assert(((sizeof(dstT) == sizeof(half)) || (sizeof(dstT) == sizeof(int32_t))),
            "dstT only support half or int32_t");
        return 0;
    }
#else
    ASCENDC_ASSERT((false), "ScalarCast is not supported on current device");
    return 0;
#endif
}
} // namespace AscendC
#endif // ASCENDC_KERNEL_SCALAR_IMPL_H
