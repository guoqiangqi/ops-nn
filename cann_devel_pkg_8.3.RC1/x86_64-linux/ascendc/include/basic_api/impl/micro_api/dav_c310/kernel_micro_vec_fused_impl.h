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
 * \file kernel_micro_vec_cmpsel_impl.h
 * \brief
 */
#ifndef ASCENDC_MODULE_MICRO_VEC_FUSED_IMPL_H
#define ASCENDC_MODULE_MICRO_VEC_FUSED_IMPL_H

namespace AscendC {
namespace MicroAPI {
template <typename T, typename U, typename ScalarT, RegLayout layout, typename RegT, typename RegU>
__simd_callee__ inline void FusedMulsCastImpl(RegT &dstReg, RegU &srcReg, ScalarT scalar, MaskReg &mask)
{
    using ActualT = typename RegT::ActualT;
    using ActualU = typename RegU::ActualT;
    static_assert(std::is_same_v<T, DefaultType> || std::is_same_v<T, ActualT>, "T type is not correct!");
    static_assert(std::is_same_v<U, DefaultType> || std::is_same_v<U, ActualU>, "U type is not correct!");
    static_assert(SupportType<Tuple<ActualT, ActualU, ScalarT>, Tuple<half, float, float>>(),
        "current data type is not supported on current device!");
    static_assert(SupportEnum<layout, RegLayout::ZERO, RegLayout::ONE>(),
        "current FusedMulsCast api only supported RegLayout ZERO, ONE on current device!");

    constexpr auto partModeValue = std::integral_constant<::Part, static_cast<::Part>(layout)>();
    vmulscvt(dstReg, srcReg, scalar, mask, partModeValue);
}

template <typename T, MaskMergeMode mode, typename RegT>
__simd_callee__ inline void FusedAbsSubImpl(RegT &dstReg, RegT &srcReg0, RegT &srcReg1, MaskReg &mask)
{
    using ActualT = typename RegT::ActualT;
    static_assert(std::is_same_v<T, DefaultType> || std::is_same_v<T, ActualT>, "T type is not correct!");
    static_assert(SupportType<ActualT, half, float, int64_t>(), "current data type is not supported on current device!");
    static_assert(SupportEnum<mode, MaskMergeMode::ZEROING>(),
        "current FusedAbsSub api only supported Mode ZEROING on current device!");
    if constexpr(sizeof(ActualT) == 8) {
        if constexpr (CheckRegTrait<RegT, RegTraitNumOne>()) {
            MaskReg maskTrait2;
            MaskPack(maskTrait2, mask);
            RegTensor<ActualT, RegTraitNumTwo> traitTwoSrcReg0;
            RegTensor<ActualT, RegTraitNumTwo> traitTwoSrcReg1;
            RegTensor<ActualT, RegTraitNumTwo> traitTwoDstReg;
            B64TraitOneToTaitTwo(traitTwoSrcReg0, srcReg0);
            B64TraitOneToTaitTwo(traitTwoSrcReg1, srcReg1);
            Sub(traitTwoDstReg, traitTwoSrcReg0, traitTwoSrcReg1, maskTrait2);
            Abs(traitTwoDstReg, traitTwoDstReg, maskTrait2);
            B64TraitTwoToTaitOne(dstReg, traitTwoDstReg);
        } else if constexpr (CheckRegTrait<RegT, RegTraitNumTwo>()) {
            Sub(dstReg, srcReg0, srcReg1, mask);
            Abs(dstReg, dstReg, mask);
        }
    }
    else {
        constexpr auto modeValue = GetMaskMergeMode<mode>();
        vabsdif(dstReg, srcReg0, srcReg1, mask, modeValue);
    }
}
template <typename T, typename U, RegLayout layout, MaskMergeMode mode, typename RegT, typename RegU>
__simd_callee__ inline void FusedExpSubImpl(RegT &dstReg, RegU &srcReg0, RegU &srcReg1, MaskReg &mask)
{
    using ActualT = typename RegT::ActualT;
    using ActualU = typename RegU::ActualT;
    static_assert(std::is_same_v<T, DefaultType> || std::is_same_v<T, ActualT>, "T type is not correct!");
    static_assert(std::is_same_v<U, DefaultType> || std::is_same_v<U, ActualU>, "U type is not correct!");
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
    static_assert(SupportType<Tuple<ActualT, ActualU>, Tuple<half, half>, Tuple<float, float>>(),
        "current data type is not supported on current device!");
#else
    static_assert(SupportType<Tuple<ActualT, ActualU>, Tuple<float, float>, Tuple<float, half>>(),
        "current data type is not supported on current device!");
#endif
    static_assert(SupportEnum<layout, RegLayout::ZERO, RegLayout::ONE>(),
        "current FusedExpSub api only supported RegLayout ZERO, ONE on current device!");
    static_assert(SupportEnum<mode, MaskMergeMode::ZEROING>(),
        "current FusedExpSub api only supported Mode ZEROING on current device!");
    constexpr auto modeValue = GetMaskMergeMode<mode>();
    constexpr auto partModeValue = std::integral_constant<::Part, static_cast<::Part>(layout)>();
    vexpdif(dstReg, srcReg0, srcReg1, mask, partModeValue);
}

template <typename T, MaskMergeMode mode = MaskMergeMode::ZEROING, typename RegT>
__simd_callee__ inline void FusedMulDstAddImpl(RegT &dstReg, RegT &srcReg0, RegT &srcReg1, MaskReg &mask)
{
    using ActualT = typename RegT::ActualT;
    static_assert(std::is_same_v<T, DefaultType> || std::is_same_v<T, ActualT>, "T type is not correct!");
    static_assert(SupportType<ActualT, half, float, bfloat16_t>(), "current data type is not supported on current device!");
    static_assert(SupportEnum<mode, MaskMergeMode::ZEROING>(), "FusedMulDstAdd only support Mode ZEROING");
    constexpr auto modeValue = GetMaskMergeMode<mode>();
    vmadd(dstReg, srcReg0, srcReg1, mask, modeValue);
}
}
} // namespace AscendC
#endif // ASCENDC_MODULE_MICRO_VEC_FUSED_IMPL_H