/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file kernel_micro_vec_duplicate_impl.h
 * \brief
 */
#ifndef ASCENDC_MODULE_MICRO_VEC_DUPLICATE_IMPL_H
#define ASCENDC_MODULE_MICRO_VEC_DUPLICATE_IMPL_H

#include "kernel_tensor.h"
#include "micro_api/kernel_micro_utils.h"

namespace AscendC {
namespace MicroAPI {
template <typename T1, typename RegT>
__simd_callee__ inline void DuplicateComplexTraitTwoImpl(RegT &dstReg, T1 scalar)
{
    using ActualT = typename RegT::ActualT;
    static_assert(SupportType<ActualT, complex32, complex64>(), "current data type is not supported on current device!");
    static_assert(CheckRegTrait<RegT, RegTraitNumTwo>(), "RegT should be RegTraitNumTwo for DuplicateComplexTraitTwoImpl");
    ActualT scalarAux(scalar);
    vbr((RegTensor<typename ActualT::EleType> &)dstReg.reg[0], scalarAux.real);
    vbr((RegTensor<typename ActualT::EleType> &)dstReg.reg[1], scalarAux.imag);
}

template <typename T1, typename RegT>
__simd_callee__ inline void DuplicateB64Impl(RegT &dstReg, T1 scalar)
{
    using ActualT = typename RegT::ActualT;
    static_assert(sizeof(ActualT) == 8, "data type should be B64");
    static_assert(CheckRegTrait<RegT, RegTraitNumTwo>(), "RegT should be RegTraitNumTwo for DuplicateB64Impl");
    if constexpr (SupportType<ActualT, complex64>()) {
        DuplicateComplexTraitTwoImpl(dstReg, scalar);
    } else {
        vbr((RegTensor<uint32_t> &)dstReg.reg[0], static_cast<uint32_t>(scalar));
        if constexpr (sizeof(T1) == 8) {
            vbr((RegTensor<uint32_t> &)dstReg.reg[1], static_cast<uint32_t>(scalar >> 32));
        } else if constexpr (IsSameType<T1, uint32_t>::value) {
            vbr((RegTensor<uint32_t> &)dstReg.reg[1], 0);
        } else {
            vbr((RegTensor<uint32_t> &)dstReg.reg[1], static_cast<uint32_t>(scalar >> 31));
        }
    }
}

template <typename T = DefaultType, typename T1, typename RegT>
__simd_callee__ inline void DuplicateImpl(RegT &dstReg, T1 scalar)
{
    using ActualT = typename RegT::ActualT;
    static_assert(Std::is_same_v<T, DefaultType> || Std::is_same_v<T, ActualT>, "T type is not correct!");
    static_assert((SupportType<ActualT, bool, int8_t, uint8_t, fp4x2_e2m1_t, fp4x2_e1m2_t, hifloat8_t, fp8_e5m2_t,
                               fp8_e4m3fn_t, fp8_e8m0_t, uint16_t, int16_t, bfloat16_t, uint32_t, int32_t, float,
                               half, uint64_t, int64_t, complex32, complex64>()),
                  "current data type is not supported on current device!");
    static_assert(Std::is_convertible<T1, ActualT>(), "Scalar data type could be converted to RegTensor data type");

    if constexpr (IsSameType<ActualT, bool>::value) {
        vbr((RegTensor<int8_t> &)dstReg, (int8_t)scalar);
    } else if constexpr (IsSameType<ActualT, fp4x2_e2m1_t>::value || IsSameType<ActualT, fp4x2_e1m2_t>::value ||
                         IsSameType<ActualT, hifloat8_t>::value || IsSameType<ActualT, fp8_e8m0_t>::value ||
                         IsSameType<ActualT, fp8_e5m2_t>::value || IsSameType<ActualT, fp8_e4m3fn_t>::value) {
        vbr((RegTensor<int8_t> &)dstReg, scalar);
    } else if constexpr (sizeof(ActualT) != 8) {
        if constexpr (SupportType<ActualT, complex32>()) {
            if constexpr (CheckRegTrait<RegT, RegTraitNumOne>()) {
                RegTensor<ActualT, RegTraitNumTwo> traitTwoDstReg;
                DuplicateComplexTraitTwoImpl(traitTwoDstReg, scalar);
                B32TraitTwoToTaitOne(dstReg, traitTwoDstReg);
            } else {
                DuplicateComplexTraitTwoImpl(dstReg, scalar);
            }
        } else {
            vbr(dstReg, (ActualT)scalar);
        }
    } else {
        if constexpr (CheckRegTrait<RegT, RegTraitNumOne>()) {
            RegTensor<ActualT, RegTraitNumTwo> traitTwoDstReg;
            DuplicateB64Impl(traitTwoDstReg, scalar);
            B64TraitTwoToTaitOne(dstReg, traitTwoDstReg);
        } else if constexpr (CheckRegTrait<RegT, RegTraitNumTwo>()) {
            RegT dstTemp;
            DuplicateB64Impl(dstTemp, scalar);
            dstReg = dstTemp;
        }
    }
}

template <MaskMergeMode mode = MaskMergeMode::ZEROING, typename T1, typename RegT>
__simd_callee__ inline void DuplicateComplexTraitTwoImpl(RegT &dstReg, T1 scalar, MaskReg &mask)
{
    using ActualT = typename RegT::ActualT;
    static_assert(SupportType<ActualT, complex32, complex64>(), "current data type is not supported on current device!");
    static_assert(CheckRegTrait<RegT, RegTraitNumTwo>(), "RegT should be RegTraitNumTwo for DuplicateComplexTraitTwoImpl");
    ActualT scalarAux(scalar);
    constexpr auto modeValue = GetMaskMergeMode<mode>();
    vdup((RegTensor<typename ActualT::EleType> &)dstReg.reg[0], scalarAux.real, mask, modeValue);
    vdup((RegTensor<typename ActualT::EleType> &)dstReg.reg[1], scalarAux.imag, mask, modeValue);
}

template <MaskMergeMode mode = MaskMergeMode::ZEROING, typename T1, typename RegT>
__simd_callee__ inline void DuplicateB64Impl(RegT &dstReg, T1 scalar, MaskReg &mask)
{
    using ActualT = typename RegT::ActualT;
    static_assert(sizeof(ActualT) == 8, "data type should be B64");
    static_assert(CheckRegTrait<RegT, RegTraitNumTwo>(), "RegT should be RegTraitNumTwo for DuplicateB64Impl");
    constexpr auto modeValue = GetMaskMergeMode<mode>();
    if constexpr (SupportType<ActualT, complex64>()) {
        DuplicateComplexTraitTwoImpl(dstReg, scalar, mask);
    } else {
        vdup((RegTensor<uint32_t> &)dstReg.reg[0], static_cast<uint32_t>(scalar), mask, modeValue);
        if constexpr (sizeof(T1) == 8) {
            vdup((RegTensor<uint32_t> &)dstReg.reg[1], static_cast<uint32_t>(scalar >> 32), mask, modeValue);
        } else if constexpr (IsSameType<T1, uint32_t>::value) {
            vdup((RegTensor<uint32_t> &)dstReg.reg[1], 0, mask, modeValue);
        } else {
            vdup((RegTensor<uint32_t> &)dstReg.reg[1], static_cast<uint32_t>(scalar >> 31), mask, modeValue);
        }
    }
}

template <typename T = DefaultType, MaskMergeMode mode = MaskMergeMode::ZEROING, typename T1, typename RegT>
__simd_callee__ inline void DuplicateImpl(RegT &dstReg, T1 scalar, MaskReg &mask)
{
    using ActualT = typename RegT::ActualT;
    static_assert(Std::is_same_v<T, DefaultType> || Std::is_same_v<T, ActualT>, "T type is not correct!");
    static_assert((SupportType<ActualT, bool, int8_t, uint8_t, fp4x2_e2m1_t, fp4x2_e1m2_t, hifloat8_t, fp8_e5m2_t,
                               fp8_e4m3fn_t, fp8_e8m0_t, uint16_t, int16_t, bfloat16_t, uint32_t, int32_t, float,
                               half, uint64_t, int64_t, complex32, complex64>()),
                  "current data type is not supported on current device!");
    static_assert(Std::is_convertible<T1, ActualT>(), "Scalar data type could be converted to RegTensor data type");
    ASCENDC_ASSERT((mode != MaskMergeMode::UNKNOWN), { KERNEL_LOG(KERNEL_ERROR, "The MergeMode only support: MODE_MERGING, MODE_ZEROING."); });
    constexpr auto modeValue = GetMaskMergeMode<mode>();
    if constexpr (IsSameType<ActualT, bool>::value) {
        vdup((RegTensor<int8_t> &)dstReg, (int8_t)scalar, mask, modeValue);
    } else if constexpr (IsSameType<ActualT, fp4x2_e2m1_t>::value || IsSameType<ActualT, fp4x2_e1m2_t>::value ||
                         IsSameType<ActualT, hifloat8_t>::value || IsSameType<ActualT, fp8_e8m0_t>::value ||
                         IsSameType<ActualT, fp8_e5m2_t>::value || IsSameType<ActualT, fp8_e4m3fn_t>::value) {
        vdup((RegTensor<int8_t> &)dstReg, scalar, mask, modeValue);
    } else if constexpr (sizeof(ActualT) != 8) {
        if constexpr (IsSameType<ActualT, complex32>::value) {
            if constexpr (CheckRegTrait<RegT, RegTraitNumOne>()) {
                MaskReg maskTrait2;
                MaskPack(maskTrait2, mask);
                RegTensor<ActualT, RegTraitNumTwo> traitTwoDstReg;
                DuplicateComplexTraitTwoImpl(traitTwoDstReg, scalar, maskTrait2);
                B32TraitTwoToTaitOne(dstReg, traitTwoDstReg);
            } else {
                DuplicateComplexTraitTwoImpl(dstReg, scalar, mask);
            }
        } else {
            vdup(dstReg, (ActualT)scalar, mask, modeValue);
        }
    } else {
        if constexpr (CheckRegTrait<RegT, RegTraitNumOne>()) {
            MaskReg maskTrait2;
            MaskPack(maskTrait2, mask);
            RegTensor<ActualT, RegTraitNumTwo> traitTwoDstReg;
            DuplicateB64Impl<mode>(traitTwoDstReg, scalar, maskTrait2);
            B64TraitTwoToTaitOne(dstReg, traitTwoDstReg);
        } else if constexpr (CheckRegTrait<RegT, RegTraitNumTwo>()) {
            RegT dstTemp;
            DuplicateB64Impl<mode>(dstTemp, scalar, mask);
            dstReg = dstTemp;
        }
    }
}

template <HighLowPart pos = HighLowPart::LOWEST, MaskMergeMode mode = MaskMergeMode::ZEROING,
    typename RegT>
__simd_callee__ inline void DuplicateComplexTraitTwoImpl(RegT &dstReg, RegT &srcReg, MaskReg &mask)
{
    using ActualT = typename RegT::ActualT;
    static_assert(SupportType<ActualT, complex32, complex64>(), "current data type is not supported on current device!");
    static_assert(CheckRegTrait<RegT, RegTraitNumTwo>(), "RegT should be RegTraitNumTwo for DuplicateComplexTraitTwoImpl");
    constexpr auto posValue = std::integral_constant<::Pos, static_cast<::Pos>(pos)>();
    constexpr auto modeValue = GetMaskMergeMode<mode>();
    vdup((RegTensor<typename ActualT::EleType> &)dstReg.reg[0], (RegTensor<typename ActualT::EleType> &)srcReg.reg[0],
        mask, posValue, modeValue);
    vdup((RegTensor<typename ActualT::EleType> &)dstReg.reg[1], (RegTensor<typename ActualT::EleType> &)srcReg.reg[1],
        mask, posValue, modeValue);
}

template <HighLowPart pos = HighLowPart::LOWEST, MaskMergeMode mode = MaskMergeMode::ZEROING,
    typename RegT>
__simd_callee__ inline void DuplicateB64Impl(RegT &dstReg, RegT &srcReg, MaskReg &mask)
{
    using ActualT = typename RegT::ActualT;
    static_assert(sizeof(ActualT) == 8, "data type should be B64");
    static_assert(CheckRegTrait<RegT, RegTraitNumTwo>(), "RegT should be RegTraitNumTwo for DuplicateB64Impl");
    if constexpr (SupportType<ActualT, complex64>()) {
        DuplicateComplexTraitTwoImpl(dstReg, srcReg, mask);
    } else {
        constexpr auto posValue = std::integral_constant<::Pos, static_cast<::Pos>(pos)>();
        constexpr auto modeValue = GetMaskMergeMode<mode>();
        vdup((RegTensor<uint32_t> &)dstReg.reg[0], (RegTensor<uint32_t> &)srcReg.reg[0], mask, posValue, modeValue);
        vdup((RegTensor<uint32_t> &)dstReg.reg[1], (RegTensor<uint32_t> &)srcReg.reg[1], mask, posValue, modeValue);
    }
}

template <typename T = DefaultType, HighLowPart pos = HighLowPart::LOWEST, MaskMergeMode mode = MaskMergeMode::ZEROING,
    typename RegT>
__simd_callee__ inline void DuplicateImpl(RegT &dstReg, RegT &srcReg, MaskReg &mask)
{
    using ActualT = typename RegT::ActualT;
    static_assert(Std::is_same_v<T, DefaultType> || Std::is_same_v<T, ActualT>, "T type is not correct!");
    static_assert((SupportType<ActualT, bool, int8_t, uint8_t, fp4x2_e2m1_t, fp4x2_e1m2_t, hifloat8_t, fp8_e5m2_t,
                               fp8_e4m3fn_t, fp8_e8m0_t, uint16_t, int16_t, bfloat16_t, uint32_t, int32_t, float,
                               half, uint64_t, int64_t, complex32, complex64>()),
                  "current data type is not supported on current device!");
    ASCENDC_ASSERT((mode != MaskMergeMode::UNKNOWN), { KERNEL_LOG(KERNEL_ERROR, "The MergeMode only support: MODE_MERGING, MODE_ZEROING."); });
    constexpr auto posValue = std::integral_constant<::Pos, static_cast<::Pos>(pos)>();
    constexpr auto modeValue = GetMaskMergeMode<mode>();
    if constexpr (IsSameType<ActualT, bool>::value) {
        vdup((RegTensor<int8_t> &)dstReg, (RegTensor<int8_t> &)srcReg, mask, posValue, modeValue);
    } else if constexpr (IsSameType<ActualT, fp4x2_e2m1_t>::value || IsSameType<ActualT, fp4x2_e1m2_t>::value ||
                         IsSameType<ActualT, hifloat8_t>::value || IsSameType<ActualT, fp8_e8m0_t>::value ||
                         IsSameType<ActualT, fp8_e5m2_t>::value || IsSameType<ActualT, fp8_e4m3fn_t>::value) {
        vdup((RegTensor<int8_t> &)dstReg, (RegTensor<int8_t> &)srcReg, mask, posValue, modeValue);
    } else if constexpr (sizeof(ActualT) != 8) {
        if constexpr (IsSameType<ActualT, complex32>::value) {
            if constexpr (CheckRegTrait<RegT, RegTraitNumOne>()) {
                MaskReg maskTrait2;
                MaskPack(maskTrait2, mask);
                RegTensor<ActualT, RegTraitNumTwo> traitTwoDstReg;
                RegTensor<ActualT, RegTraitNumTwo> traitTwoSrcReg;
                B32TraitOneToTaitTwo(traitTwoSrcReg, srcReg);
                DuplicateComplexTraitTwoImpl(traitTwoDstReg, traitTwoSrcReg, maskTrait2);
                B32TraitTwoToTaitOne(dstReg, traitTwoDstReg);
            } else {
                DuplicateComplexTraitTwoImpl(dstReg, srcReg, mask);
            }
        } else {
            vdup(dstReg, srcReg, mask, posValue, modeValue);
        }
    } else {
        if constexpr (CheckRegTrait<RegT, RegTraitNumOne>()) {
            MaskReg maskTrait2;
            MaskPack(maskTrait2, mask);
            RegTensor<ActualT, RegTraitNumTwo> traitTwoDstReg;
            RegTensor<ActualT, RegTraitNumTwo> traitTwoSrcReg;
            B64TraitOneToTaitTwo(traitTwoSrcReg, srcReg);
            DuplicateB64Impl<pos, mode>(traitTwoDstReg, traitTwoSrcReg, maskTrait2);
            B64TraitTwoToTaitOne(dstReg, traitTwoDstReg);
        } else if constexpr (CheckRegTrait<RegT, RegTraitNumTwo>()) {
            RegT dstTemp;
            DuplicateB64Impl<pos, mode>(dstTemp, srcReg, mask);
            dstReg = dstTemp;
        }
    }
}

template <typename RegT>
__simd_callee__ inline void InterleaveB64Impl(RegT &dstReg0, RegT &dstReg1, RegT &srcReg0, RegT &srcReg1)
{
    using ActualT = typename RegT::ActualT;
    static_assert(sizeof(ActualT) == 8, "data type should be B64");
    static_assert(CheckRegTrait<RegT, RegTraitNumTwo>(), "RegT should be RegTraitNumTwo for InterleaveB64Impl");
    Interleave((RegTensor<uint32_t> &)dstReg0.reg[0], (RegTensor<uint32_t> &)dstReg1.reg[0],
        (RegTensor<uint32_t> &)srcReg0.reg[0], (RegTensor<uint32_t> &)srcReg1.reg[0]);
    Interleave((RegTensor<uint32_t> &)dstReg0.reg[1], (RegTensor<uint32_t> &)dstReg1.reg[1],
        (RegTensor<uint32_t> &)srcReg0.reg[1], (RegTensor<uint32_t> &)srcReg1.reg[1]);
}

template <typename T = DefaultType, typename RegT>
__simd_callee__ inline void InterleaveImpl(RegT &dstReg0, RegT &dstReg1, RegT &srcReg0, RegT &srcReg1)
{
    using ActualT = typename RegT::ActualT;
    static_assert(Std::is_same_v<T, DefaultType> || Std::is_same_v<T, ActualT>, "T type is not correct!");
    static_assert(SupportBytes<ActualT, 1, 2, 4, 8>(), "Interleave only support type bool/b8/b16/b32/b64 on current device");
    if constexpr (sizeof(ActualT) == 1) {
        vintlv((RegTensor<int8_t> &)dstReg0, (RegTensor<int8_t> &)dstReg1, (RegTensor<int8_t> &)srcReg0, (RegTensor<int8_t> &)srcReg1);
    } else if constexpr (sizeof(ActualT) == 2) {
        vintlv((RegTensor<int16_t> &)dstReg0, (RegTensor<int16_t> &)dstReg1, (RegTensor<int16_t> &)srcReg0, (RegTensor<int16_t> &)srcReg1);
    } else if constexpr (sizeof(ActualT) == 4) {
        vintlv((RegTensor<int32_t> &)dstReg0, (RegTensor<int32_t> &)dstReg1, (RegTensor<int32_t> &)srcReg0, (RegTensor<int32_t> &)srcReg1);
    } else {
        static_assert(CheckRegTrait<RegT, RegTraitNumTwo>(), "Interleave only support RegTraitNumTwo on current device");
        RegT dstTemp0;
        RegT dstTemp1;
        InterleaveB64Impl(dstTemp0, dstTemp1, srcReg0, srcReg1);
        dstReg0 = dstTemp0;
        dstReg1 = dstTemp1;
    }
}

template <typename RegT>
__simd_callee__ inline void DeInterleaveB64Impl(RegT &dstReg0, RegT &dstReg1, RegT &srcReg0, RegT &srcReg1)
{
    using ActualT = typename RegT::ActualT;
    static_assert(sizeof(ActualT) == 8, "data type should be B64");
    static_assert(CheckRegTrait<RegT, RegTraitNumTwo>(), "RegT should be RegTraitNumTwo for DeInterleaveB64Impl");
    DeInterleave((RegTensor<uint32_t> &)dstReg0.reg[0], (RegTensor<uint32_t> &)dstReg1.reg[0],
        (RegTensor<uint32_t> &)srcReg0.reg[0], (RegTensor<uint32_t> &)srcReg1.reg[0]);
    DeInterleave((RegTensor<uint32_t> &)dstReg0.reg[1], (RegTensor<uint32_t> &)dstReg1.reg[1],
        (RegTensor<uint32_t> &)srcReg0.reg[1], (RegTensor<uint32_t> &)srcReg1.reg[1]);
}

template <typename T = DefaultType, typename RegT>
__simd_callee__ inline void DeInterleaveImpl(RegT &dstReg0, RegT &dstReg1, RegT &srcReg0, RegT &srcReg1)
{
    using ActualT = typename RegT::ActualT;
    static_assert(Std::is_same_v<T, DefaultType> || Std::is_same_v<T, ActualT>, "T type is not correct!");
    static_assert(SupportBytes<ActualT, 1, 2, 4, 8>(),
        "DeInterleave only support type bool/b8/b16/b32/b64 on current device");
    if constexpr (sizeof(ActualT) == 1) {
        vdintlv((RegTensor<int8_t> &)dstReg0, (RegTensor<int8_t> &)dstReg1, (RegTensor<int8_t> &)srcReg0, (RegTensor<int8_t> &)srcReg1);
    } else if constexpr (sizeof(ActualT) == 2) {
        vdintlv((RegTensor<int16_t> &)dstReg0, (RegTensor<int16_t> &)dstReg1, (RegTensor<int16_t> &)srcReg0, (RegTensor<int16_t> &)srcReg1);
    } else if constexpr (sizeof(ActualT) == 4) {
        vdintlv((RegTensor<int32_t> &)dstReg0, (RegTensor<int32_t> &)dstReg1, (RegTensor<int32_t> &)srcReg0, (RegTensor<int32_t> &)srcReg1);
    } else {
        static_assert(CheckRegTrait<RegT, RegTraitNumTwo>(), "DeInterleave only support RegTraitNumTwo on current device");
        RegT dstTemp0;
        RegT dstTemp1;
        DeInterleaveB64Impl(dstTemp0, dstTemp1, srcReg0, srcReg1);
        dstReg0 = dstTemp0;
        dstReg1 = dstTemp1;
    }
}
} // namespace MicroAPI
} // namespace AscendC
#endif // ASCENDC_MODULE_MICRO_VEC_DUPLICATE_IMPL_H
