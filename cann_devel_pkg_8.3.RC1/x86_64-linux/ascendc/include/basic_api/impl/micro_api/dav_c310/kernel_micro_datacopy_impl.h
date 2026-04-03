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
 * \file kernel_micro_datacopy_impl.h
 * \brief
 */
#ifndef ASCENDC_MODULE_MICRO_DATACOPY_IMPL_H
#define ASCENDC_MODULE_MICRO_DATACOPY_IMPL_H


namespace AscendC {
namespace MicroAPI {
template <int OutputNum, LoadDist dist> __simd_callee__ inline void CheckLoadDist()
{
    if constexpr (OutputNum == 1) {
        static_assert(SupportEnum<dist, LoadDist::DIST_NORM, LoadDist::DIST_BRC_B8, LoadDist::DIST_BRC_B16,
            LoadDist::DIST_BRC_B32, LoadDist::DIST_US_B8, LoadDist::DIST_US_B16, LoadDist::DIST_DS_B8,
            LoadDist::DIST_DS_B16, LoadDist::DIST_UNPACK_B8, LoadDist::DIST_UNPACK_B16, LoadDist::DIST_BLK,
            LoadDist::DIST_E2B_B16, LoadDist::DIST_E2B_B32, LoadDist::DIST_UNPACK_B32, LoadDist::DIST_UNPACK4_B8>(),
            "DataCopy not support this dist on current device");
    } else {
        static_assert(SupportEnum<dist, LoadDist::DIST_DINTLV_B8, LoadDist::DIST_DINTLV_B16,
            LoadDist::DIST_DINTLV_B32>(),
            "DataCopy not support this dist on current device");
    }
}

template <int InputNum, StoreDist dist> __simd_callee__ inline void CheckStoreDist()
{
    if constexpr (InputNum == 1) {
        static_assert(SupportEnum<dist, StoreDist::DIST_NORM_B8, StoreDist::DIST_NORM_B16, StoreDist::DIST_NORM_B32,
            StoreDist::DIST_FIRST_ELEMENT_B8, StoreDist::DIST_FIRST_ELEMENT_B16, StoreDist::DIST_FIRST_ELEMENT_B32,
            StoreDist::DIST_PACK_B16, StoreDist::DIST_PACK_B32, StoreDist::DIST_PACK_B64, StoreDist::DIST_PACK4_B32,
            StoreDist::DIST_NORM>(),
            "DataCopy not support this dist on current device");
    } else {
        static_assert(
            SupportEnum<dist, StoreDist::DIST_INTLV_B8, StoreDist::DIST_INTLV_B16, StoreDist::DIST_INTLV_B32>(),
            "DataCopy not support this dist on current device");
    }
}

// vlds norm
template <typename T = DefaultType, LoadDist dist = LoadDist::DIST_NORM, typename RegT>
__simd_callee__ inline void DataCopyImpl(RegT &dstReg, __local_mem__ T *srcUbAddr)
{
    using ActualT = typename RegT::ActualT;
    static_assert(std::is_same_v<T, DefaultType> || std::is_same_v<T, ActualT>, "T type is not correct!");
    CheckLoadDist<1, dist>();
    constexpr auto distValue = std::integral_constant<::Dist, static_cast<::Dist>(dist)>();

    if constexpr (SupportType<ActualT, fp4x2_e2m1_t, fp4x2_e1m2_t, hifloat8_t, fp8_e5m2_t, fp8_e4m3fn_t,
        int4x2_t>()) {
        vlds((RegTensor<uint8_t> &)dstReg, (__ubuf__ uint8_t *)srcUbAddr, 0, distValue);
    } else if constexpr (SupportBytes<ActualT, 8>()) {
        if constexpr (CheckRegTrait<RegT, RegTraitNumOne>()) {
            vlds((RegTensor<uint32_t> &)dstReg, (__local_mem__ uint32_t *)srcUbAddr, 0, distValue);
        } else if constexpr (CheckRegTrait<RegT, RegTraitNumTwo>()) {
            constexpr auto dintlvDist =
                std::integral_constant<::Dist, static_cast<::Dist>(LoadDist::DIST_DINTLV_B32)>();
            vlds((RegTensor<uint32_t> &)dstReg.reg[0], (RegTensor<uint32_t> &)dstReg.reg[1],
                (__local_mem__ uint32_t *)srcUbAddr, 0, dintlvDist);
        }
    } else {
        if constexpr(SupportType<ActualT, complex32>() && (CheckRegTrait<RegT, RegTraitNumTwo>())) {
            constexpr auto dintlvDist =
                std::integral_constant<::Dist, static_cast<::Dist>(LoadDist::DIST_DINTLV_B16)>();
            vlds((RegTensor<uint16_t> &)dstReg.reg[0], (RegTensor<uint16_t> &)dstReg.reg[1],
                (__local_mem__ uint16_t *)srcUbAddr, 0, dintlvDist);
        } else {
            static_assert(SupportBytes<ActualT, 1, 2, 4, 8>(),
                "DataCopy only support type b8/b16/b32/b64 on current device");
            if constexpr (std::is_same_v<T, bool>) {
                vlds((RegTensor<int8_t> &)dstReg, (__ubuf__ int8_t *)srcUbAddr, 0, distValue);
            } else if constexpr (std::is_same_v<T, complex32>) {
                vlds((RegTensor<int32_t> &)dstReg, (__ubuf__ int32_t *)srcUbAddr, 0, distValue);
            } else {
                vlds(dstReg, srcUbAddr, 0, distValue);
            }
        }
    }
}

// vlds postupdate
template <typename T = DefaultType, PostLiteral postMode, LoadDist dist = LoadDist::DIST_NORM, typename RegT>
__simd_callee__ inline void DataCopyImpl(RegT &dstReg, __local_mem__ T *&srcUbAddr, int32_t postUpdateStride)
{
    using ActualT = typename RegT::ActualT;
    static_assert(std::is_same_v<T, DefaultType> || std::is_same_v<T, ActualT>, "T type is not correct!");
    CheckLoadDist<1, dist>();
    constexpr auto distValue = std::integral_constant<::Dist, static_cast<::Dist>(dist)>();
    constexpr auto postValue = std::integral_constant<::Post, static_cast<::Post>(postMode)>();

    if constexpr (SupportType<ActualT, fp4x2_e2m1_t, fp4x2_e1m2_t, hifloat8_t, fp8_e5m2_t, fp8_e4m3fn_t,
        int4x2_t>()) {
        vlds((RegTensor<uint8_t> &)dstReg, (__ubuf__ uint8_t *&)srcUbAddr, postUpdateStride, distValue, postValue);
    } else if constexpr (SupportBytes<ActualT, 8>()) {
        if constexpr (CheckRegTrait<RegT, RegTraitNumOne>()) {
            vlds((RegTensor<uint32_t> &)dstReg, (__local_mem__ uint32_t *&)srcUbAddr, postUpdateStride * 2, distValue,
                postValue);
        } else if constexpr (CheckRegTrait<RegT, RegTraitNumTwo>()) {
            constexpr auto dintlvDist =
                std::integral_constant<::Dist, static_cast<::Dist>(LoadDist::DIST_DINTLV_B32)>();
            vlds((RegTensor<uint32_t> &)dstReg.reg[0], (RegTensor<uint32_t> &)dstReg.reg[1],
                (__local_mem__ uint32_t *&)srcUbAddr, postUpdateStride * 2, dintlvDist, postValue);
        }
    } else {
        if constexpr(SupportType<ActualT, complex32>() && (CheckRegTrait<RegT, RegTraitNumTwo>())) {
            constexpr auto dintlvDist =
                std::integral_constant<::Dist, static_cast<::Dist>(LoadDist::DIST_DINTLV_B16)>();
            vlds((RegTensor<uint16_t> &)dstReg.reg[0], (RegTensor<uint16_t> &)dstReg.reg[1],
                (__local_mem__ uint16_t *&)srcUbAddr, postUpdateStride * 2, dintlvDist, postValue);
        } else {
            static_assert(SupportBytes<ActualT, 1, 2, 4, 8>(),
                "DataCopy only support type b8/b16/b32/b64 on current device");
            if constexpr (std::is_same_v<T, bool>) {
                vlds((RegTensor<int8_t> &)dstReg, (__ubuf__ int8_t *&)srcUbAddr, postUpdateStride, distValue, postValue);
            } else if constexpr (SupportBytes<ActualT, 4>()) {
                vlds((RegTensor<int32_t> &)dstReg, (__ubuf__ int32_t *&)srcUbAddr, postUpdateStride, distValue, postValue);
            } else {
                vlds(dstReg, srcUbAddr, postUpdateStride, distValue, postValue);
            }
        }
    }
}

// vld areg
template <typename T = DefaultType, LoadDist dist = LoadDist::DIST_NORM, typename RegT>
__simd_callee__ inline void DataCopyImpl(RegT &dstReg, __local_mem__ T *srcUbAddr, AddrReg offset)
{
    using ActualT = typename RegT::ActualT;
    static_assert(std::is_same_v<T, DefaultType> || std::is_same_v<T, ActualT>, "T type is not correct!");
    static_assert(CheckRegTrait<RegT, RegTraitNumOne>(), "RegTensor only suppoort RegTraitNumOne on current device!");
    CheckLoadDist<1, dist>();
    constexpr auto distValue = std::integral_constant<::Dist, static_cast<::Dist>(dist)>();
    if constexpr (SupportType<ActualT, fp4x2_e2m1_t, fp4x2_e1m2_t, hifloat8_t, fp8_e5m2_t, fp8_e4m3fn_t,
        int4x2_t>()) {
        vld((RegTensor<uint8_t> &)dstReg, (__ubuf__ uint8_t *)srcUbAddr, offset, distValue);
    } else {
        static_assert(SupportBytes<ActualT, 1, 2, 4, 8>(),
            "DataCopy only support type b8/b16/b32/b64 on current device");
        if constexpr (std::is_same_v<T, bool>) {
            vld((RegTensor<int8_t> &)dstReg, (__ubuf__ int8_t *)srcUbAddr, offset, distValue);
        } else if constexpr (SupportBytes<ActualT, 4>()) {
            vld((RegTensor<int32_t> &)dstReg, (__ubuf__ int32_t *)srcUbAddr, offset, distValue);
        } else if constexpr (SupportBytes<ActualT, 8>()) {
            vld((RegTensor<int32_t> &)dstReg, (__ubuf__ int32_t *)srcUbAddr, offset, distValue);
        } else {
            vld(dstReg, srcUbAddr, offset, distValue);
        }
    }
}

// vlds dual norm
template <typename T = DefaultType, LoadDist dist, typename RegT>
__simd_callee__ inline void DataCopyImpl(RegT &dstReg0, RegT &dstReg1, __local_mem__ T *srcUbAddr)
{
    using ActualT = typename RegT::ActualT;
    static_assert(std::is_same_v<T, DefaultType> || std::is_same_v<T, ActualT>, "T type is not correct!");
    static_assert(CheckRegTrait<RegT, RegTraitNumOne>(), "RegTensor only suppoort RegTraitNumOne on current device!");
    CheckLoadDist<2, dist>();
    constexpr auto distValue = std::integral_constant<::Dist, static_cast<::Dist>(dist)>();
    if constexpr (SupportType<ActualT, fp4x2_e2m1_t, fp4x2_e1m2_t, hifloat8_t, fp8_e5m2_t, fp8_e4m3fn_t,
        int4x2_t>()) {
        vlds((RegTensor<uint8_t> &)dstReg0, (RegTensor<uint8_t> &)dstReg1, (__ubuf__ uint8_t *)srcUbAddr, 0, distValue);
    } else {
        static_assert(SupportBytes<ActualT, 1, 2, 4, 8>(),
            "DataCopy only support type b8/b16/b32/b64 on current device");
        if constexpr (std::is_same_v<T, bool>) {
            vlds((RegTensor<int8_t> &)dstReg0, (RegTensor<int8_t> &)dstReg1, (__ubuf__ int8_t *)srcUbAddr, 0, distValue);
        } else if constexpr (SupportBytes<ActualT, 4>()) {
            vlds((RegTensor<int32_t> &)dstReg0, (RegTensor<int32_t> &)dstReg1, (__ubuf__ int32_t *)srcUbAddr, 0, distValue);
        } else if constexpr (SupportBytes<ActualT, 8>()) {
            vlds((RegTensor<int64_t> &)dstReg0, (RegTensor<int64_t> &)dstReg1, (__ubuf__ int64_t *)srcUbAddr, 0, distValue);
        } else {
            vlds(dstReg0, dstReg1, srcUbAddr, 0, distValue);
        }
    }
}

// vlds dual postupdate
template <typename T = DefaultType, PostLiteral postMode, LoadDist dist, typename RegT>
__simd_callee__ inline void DataCopyImpl(RegT &dstReg0, RegT &dstReg1, __local_mem__ T *&srcUbAddr, int32_t postUpdateStride)
{
    using ActualT = typename RegT::ActualT;
    static_assert(std::is_same_v<T, DefaultType> || std::is_same_v<T, ActualT>, "T type is not correct!");
    static_assert(CheckRegTrait<RegT, RegTraitNumOne>(), "RegTensor only suppoort RegTraitNumOne on current device!");
    CheckLoadDist<2, dist>();
    constexpr auto distValue = std::integral_constant<::Dist, static_cast<::Dist>(dist)>();
    constexpr auto postValue = std::integral_constant<::Post, static_cast<::Post>(postMode)>();
    if constexpr (SupportType<ActualT, fp4x2_e2m1_t, fp4x2_e1m2_t, hifloat8_t, fp8_e5m2_t, fp8_e4m3fn_t,
        int4x2_t>()) {
        vlds((RegTensor<uint8_t> &)dstReg0, (__ubuf__ uint8_t *&)dstReg1, srcUbAddr, postUpdateStride, distValue,
            postValue);
    } else {
        static_assert(SupportBytes<ActualT, 1, 2, 4, 8>(),
            "DataCopy only support type b8/b16/b32/b64 on current device");
        if constexpr (std::is_same_v<T, bool>) {
            vlds((RegTensor<int8_t> &)dstReg0, (RegTensor<int8_t> &)dstReg1,
                (__ubuf__ int8_t *&)srcUbAddr, postUpdateStride, distValue, postValue);
        } else if constexpr (SupportBytes<ActualT, 4>()) {
            vlds((RegTensor<int32_t> &)dstReg0, (RegTensor<int32_t> &)dstReg1, (__ubuf__ int32_t *&)srcUbAddr,
                postUpdateStride, distValue, postValue);
        } else if constexpr (SupportBytes<ActualT, 8>()) {
            vlds((RegTensor<int64_t> &)dstReg0, (RegTensor<int64_t> &)dstReg1, (__ubuf__ int64_t *&)srcUbAddr,
                postUpdateStride, distValue, postValue);
        } else {
            vlds(dstReg0, dstReg1, srcUbAddr, postUpdateStride, distValue, postValue);
        }
    }
}

// vlds dual areg
template <typename T = DefaultType, LoadDist dist, typename RegT>
__simd_callee__ inline void DataCopyImpl(RegT &dstReg0, RegT &dstReg1, __local_mem__ T *srcUbAddr, AddrReg offset)
{
    using ActualT = typename RegT::ActualT;
    static_assert(std::is_same_v<T, DefaultType> || std::is_same_v<T, ActualT>, "T type is not correct!");
    static_assert(CheckRegTrait<RegT, RegTraitNumOne>(), "RegTensor only suppoort RegTraitNumOne on current device!");
    CheckLoadDist<2, dist>();
    constexpr auto distValue = std::integral_constant<::Dist, static_cast<::Dist>(dist)>();
    if constexpr (SupportType<ActualT, fp4x2_e2m1_t, fp4x2_e1m2_t, hifloat8_t, fp8_e5m2_t, fp8_e4m3fn_t,
        int4x2_t>()) {
        vld((RegTensor<uint8_t> &)dstReg0, (RegTensor<uint8_t> &)dstReg1, (__ubuf__ uint8_t *)srcUbAddr, offset,
            distValue);
    } else {
        static_assert(SupportBytes<ActualT, 1, 2, 4, 8>(),
            "DataCopy only support type b8/b16/b32/b64 on current device");
        if constexpr (std::is_same_v<T, bool>) {
            vld((RegTensor<int8_t> &)dstReg0, (RegTensor<int8_t> &)dstReg1, (__ubuf__ int8_t *)srcUbAddr, offset, distValue);
        } else if constexpr (SupportBytes<ActualT, 4>()) {
            vld((RegTensor<int32_t> &)dstReg0, (RegTensor<int32_t> &)dstReg1, (__ubuf__ int32_t *)srcUbAddr, offset, distValue);
        } else if constexpr (SupportBytes<ActualT, 8>()) {
            vld((RegTensor<int32_t> &)dstReg0, (RegTensor<int32_t> &)dstReg1, (__ubuf__ int32_t *)srcUbAddr, offset, distValue);
        } else {
            vld(dstReg0, dstReg1, srcUbAddr, offset, distValue);
        }
    }
}

// vsts
template <typename T = DefaultType, StoreDist dist = StoreDist::DIST_NORM, typename RegT>
__simd_callee__ inline void DataCopyImpl(__local_mem__ T *dstUbAddr, RegT &srcReg, MaskReg &mask)
{
    using ActualT = typename RegT::ActualT;
    static_assert(std::is_same_v<T, DefaultType> || std::is_same_v<T, ActualT>, "T type is not correct!");
    static_assert(CheckRegTrait<RegT, RegTraitNumOne>() || CheckRegTrait<RegT, RegTraitNumTwo>(),
        "RegTensor only suppoort RegTraitNumOne or RegTraitNumTwo on current device!");
    CheckStoreDist<1, dist>();
    constexpr auto distValue = std::integral_constant<::DistVST, static_cast<::DistVST>(GetStoreDist<T, dist>())>();
    if constexpr (SupportType<ActualT, fp4x2_e2m1_t, fp4x2_e1m2_t, hifloat8_t, fp8_e5m2_t, fp8_e4m3fn_t,
        int4x2_t>()) {
        vsts((RegTensor<uint8_t> &)srcReg, (__ubuf__ uint8_t *)dstUbAddr, 0, distValue, mask);
    } else if constexpr (SupportBytes<ActualT, 8>()) {
        MaskReg dstMask0;
        MaskReg dstMask1;
        if constexpr (CheckRegTrait<RegT, RegTraitNumOne>()) {
            constexpr auto lowerDist =
                std::integral_constant<::HiloPart, static_cast<::HiloPart>(HighLowPart::LOWEST)>();
            MaskReg tmpMask;
            ppack(tmpMask, mask, lowerDist);
            pintlv_b32(dstMask0, dstMask1, tmpMask, tmpMask);
            vsts((RegTensor<uint32_t> &)srcReg, (__ubuf__ uint32_t *)dstUbAddr, 0, distValue, dstMask0);
        } else if constexpr (CheckRegTrait<RegT, RegTraitNumTwo>()) {
            RegTensor<uint32_t> reg0;
            RegTensor<uint32_t> reg1;
            pintlv_b32(dstMask0, dstMask1, mask, mask);
            Interleave(reg0, reg1, (RegTensor<uint32_t> &)srcReg.reg[0], (RegTensor<uint32_t> &)srcReg.reg[1]);
            vsts((RegTensor<uint32_t> &)reg0, (__local_mem__ uint32_t *)dstUbAddr, 0, distValue, dstMask0);
            vsts((RegTensor<uint32_t> &)reg1, (__local_mem__ uint32_t *)dstUbAddr, VECTOR_REG_WIDTH / sizeof(uint32_t),
                distValue, dstMask1);
        }
    } else {
        if constexpr(SupportType<ActualT, complex32>() && (CheckRegTrait<RegT, RegTraitNumTwo>())) {
            MaskReg dstMask0;
            MaskReg dstMask1;
            RegTensor<uint16_t> reg0;
            RegTensor<uint16_t> reg1;
            pintlv_b16(dstMask0, dstMask1, mask, mask);
            Interleave(reg0, reg1, (RegTensor<uint16_t> &)srcReg.reg[0], (RegTensor<uint16_t> &)srcReg.reg[1]);
            vsts((RegTensor<uint16_t> &)reg0, (__local_mem__ uint16_t *)dstUbAddr, 0, distValue, dstMask0);
            vsts((RegTensor<uint16_t> &)reg1, (__local_mem__ uint16_t *)dstUbAddr, VECTOR_REG_WIDTH / sizeof(uint16_t),
                distValue, dstMask1);
        } else {
            static_assert(SupportBytes<ActualT, 1, 2, 4, 8>(),
                "DataCopy only support type b8/b16/b32/b64 on current device");
            if constexpr (std::is_same_v<T, bool>) {
                vsts((RegTensor<int8_t> &)srcReg, (__ubuf__ int8_t *)dstUbAddr, 0, distValue, mask);
            } else if constexpr (SupportBytes<ActualT, 4>()) {
                vsts((RegTensor<int32_t> &)srcReg, (__ubuf__ int32_t *)dstUbAddr, 0, distValue, mask);
            } else {
                vsts(srcReg, dstUbAddr, 0, distValue, mask);
            }
        }
    }
}

// vsts postupdate
template <typename T = DefaultType, PostLiteral postMode, StoreDist dist = StoreDist::DIST_NORM, typename RegT>
__simd_callee__ inline void DataCopyImpl(__local_mem__ T *&dstUbAddr, RegT &srcReg, int32_t postUpdateStride, MaskReg &mask)
{
    using ActualT = typename RegT::ActualT;
    static_assert(std::is_same_v<T, DefaultType> || std::is_same_v<T, ActualT>, "T type is not correct!");
    CheckStoreDist<1, dist>();
    constexpr auto distValue = std::integral_constant<::DistVST, static_cast<::DistVST>(GetStoreDist<T, dist>())>();
    constexpr auto postValue = std::integral_constant<::Post, static_cast<::Post>(postMode)>();
    if constexpr (SupportType<ActualT, fp4x2_e2m1_t, fp4x2_e1m2_t, hifloat8_t, fp8_e5m2_t, fp8_e4m3fn_t, int4x2_t>()) {
        vsts((RegTensor<uint8_t> &)srcReg, (__ubuf__ uint8_t *&)dstUbAddr, postUpdateStride, distValue, mask, postValue);
    } else if constexpr (SupportBytes<ActualT, 8>()) {
        MaskReg dstMask0, dstMask1;
        if constexpr (CheckRegTrait<RegT, RegTraitNumOne>()) {
            constexpr auto lowerDist = std::integral_constant<::HiloPart, static_cast<::HiloPart>(HighLowPart::LOWEST)>();
            MaskReg tmpMask;
            ppack(tmpMask, mask, lowerDist);
            pintlv_b32(dstMask0, dstMask1, tmpMask, tmpMask);
            vsts((RegTensor<uint32_t> &)srcReg, (__ubuf__ uint32_t *&)dstUbAddr, postUpdateStride * 2, distValue,
                dstMask0, postValue);
        } else if constexpr (CheckRegTrait<RegT, RegTraitNumTwo>()) {
            RegTensor<uint32_t> reg0, reg1;
            pintlv_b32(dstMask0, dstMask1, mask, mask);
            Interleave(reg0, reg1, (RegTensor<uint32_t> &)srcReg.reg[0], (RegTensor<uint32_t> &)srcReg.reg[1]);
            constexpr uint32_t one_repeat_num = VECTOR_REG_WIDTH / sizeof(ActualT);
            uint32_t tmpStride1 = (postUpdateStride > one_repeat_num) ? one_repeat_num : postUpdateStride;
            uint32_t tmpStride2 = (postUpdateStride > one_repeat_num) ? postUpdateStride - one_repeat_num : 0;
            vsts((RegTensor<uint32_t> &)reg0, (__local_mem__ uint32_t *&)dstUbAddr, tmpStride1 * 2, distValue, dstMask0,
                postValue);
            vsts((RegTensor<uint32_t> &)reg1, (__local_mem__ uint32_t *&)dstUbAddr, tmpStride2 * 2, distValue, dstMask1,
                postValue);
        }
    } else {
        if constexpr(SupportType<ActualT, complex32>() && (CheckRegTrait<RegT, RegTraitNumTwo>())) {
            MaskReg dstMask0;
            MaskReg dstMask1;
            RegTensor<uint16_t> reg0;
            RegTensor<uint16_t> reg1;
            pintlv_b16(dstMask0, dstMask1, mask, mask);
            Interleave(reg0, reg1, (RegTensor<uint16_t> &)srcReg.reg[0], (RegTensor<uint16_t> &)srcReg.reg[1]);
            static constexpr uint32_t one_repeat_num = VECTOR_REG_WIDTH / sizeof(ActualT);
            uint32_t tmpStride1 = (postUpdateStride > one_repeat_num) ? one_repeat_num : postUpdateStride;
            uint32_t tmpStride2 = (postUpdateStride > one_repeat_num) ? postUpdateStride - one_repeat_num : 0;
            vsts((RegTensor<uint16_t> &)reg0, (__local_mem__ uint16_t *&)dstUbAddr, tmpStride1 * 2, distValue, dstMask0,
                postValue);
            vsts((RegTensor<uint16_t> &)reg1, (__local_mem__ uint16_t *&)dstUbAddr, tmpStride2 * 2, distValue, dstMask1,
                postValue);
        } else {
            static_assert(SupportBytes<ActualT, 1, 2, 4, 8>(),
                "DataCopy only support type b8/b16/b32/b64 on current device");
            if constexpr (std::is_same_v<T, bool>) {
                vsts((RegTensor<int8_t> &)srcReg, (__ubuf__ int8_t *&)dstUbAddr, postUpdateStride, distValue, mask, postValue);
            } else if constexpr (SupportBytes<ActualT, 4>()) {
                vsts((RegTensor<int32_t> &)srcReg, (__ubuf__ int32_t *&)dstUbAddr, postUpdateStride, distValue, mask, postValue);
            } else {
                vsts(srcReg, dstUbAddr, postUpdateStride, distValue, mask, postValue);
            }
        }
    }
}

// vst areg
template <typename T = DefaultType, StoreDist dist = StoreDist::DIST_NORM, typename RegT>
__simd_callee__ inline void DataCopyImpl(__local_mem__ T *dstUbAddr, RegT &srcReg, AddrReg offset, MaskReg &mask)
{
    using ActualT = typename RegT::ActualT;
    static_assert(std::is_same_v<T, DefaultType> || std::is_same_v<T, ActualT>, "T type is not correct!");
    static_assert(CheckRegTrait<RegT, RegTraitNumOne>(), "RegTensor only suppoort RegTraitNumOne on current device!");
    CheckStoreDist<1, dist>();
    constexpr auto distValue = std::integral_constant<::DistVST, static_cast<::DistVST>(GetStoreDist<T, dist>())>();
    if constexpr (SupportType<ActualT, fp4x2_e2m1_t, fp4x2_e1m2_t, hifloat8_t, fp8_e5m2_t, fp8_e4m3fn_t,
        int4x2_t>()) {
        vst((RegTensor<uint8_t> &)srcReg, (__ubuf__ uint8_t *)dstUbAddr, offset, distValue, mask);
    } else {
        static_assert(SupportBytes<ActualT, 1, 2, 4, 8>(),
            "DataCopy only support type b8/b16/b32/b64 on current device");
        if constexpr (std::is_same_v<T, bool>) {
            vst((RegTensor<int8_t> &)srcReg, (__ubuf__ int8_t *)dstUbAddr, offset, distValue, mask);
        } else if constexpr (SupportBytes<T, 4>()) {
            vst((RegTensor<int32_t> &)srcReg, (__ubuf__ int32_t *)dstUbAddr, offset, distValue, mask);
        } else if constexpr (SupportBytes<T, 8>()) {
            // using b32 vst to simulate b64 vst
            MaskReg tmpMask;
            MaskReg emptyMask;
            MaskPack(tmpMask, mask);
            pintlv_b32(tmpMask, emptyMask, tmpMask, tmpMask);
            vst((RegTensor<int32_t> &)srcReg, (__ubuf__ int32_t *)dstUbAddr, offset, distValue, tmpMask);
        } else {
            vst(srcReg, dstUbAddr, offset, distValue, mask);
        }
    }
}

// vsts dual
template <typename T = DefaultType, StoreDist dist, typename RegT>
__simd_callee__ inline void DataCopyImpl(__local_mem__ T *dstUbAddr, RegT &srcReg0, RegT &srcReg1, MaskReg &mask)
{
    using ActualT = typename RegT::ActualT;
    static_assert(std::is_same_v<T, DefaultType> || std::is_same_v<T, ActualT>, "T type is not correct!");
    static_assert(CheckRegTrait<RegT, RegTraitNumOne>(), "RegTensor only suppoort RegTraitNumOne on current device!");
    CheckStoreDist<2, dist>();
    constexpr auto distValue = std::integral_constant<::DistVST, static_cast<::DistVST>(GetStoreDist<T, dist>())>();
    if constexpr (SupportType<ActualT, fp4x2_e2m1_t, fp4x2_e1m2_t, hifloat8_t, fp8_e5m2_t, fp8_e4m3fn_t,
        int4x2_t>()) {
        vsts((RegTensor<uint8_t> &)srcReg0, (RegTensor<uint8_t> &)srcReg1, (__ubuf__ uint8_t *)dstUbAddr, 0, distValue,
            mask);
    } else if constexpr (SupportType<ActualT, float>()) { // ccec no float signature
        vsts((RegTensor<uint32_t> &)srcReg0, (RegTensor<uint32_t> &)srcReg1, (__ubuf__ uint32_t *)dstUbAddr, 0,
            distValue, mask);
    } else {
        static_assert(SupportBytes<ActualT, 1, 2, 4, 8>(), "DataCopy only support type b8/b16/b32/b64 on current device");
        if constexpr (std::is_same_v<T, bool>) {
            vsts((RegTensor<int8_t> &)srcReg0, (RegTensor<int8_t> &)srcReg1, (__ubuf__ int8_t *)dstUbAddr, 0, distValue, mask);
        } else if constexpr (SupportBytes<ActualT, 4>()) {
            vsts(
                (RegTensor<int32_t> &)srcReg0, (RegTensor<int32_t> &)srcReg1, (__ubuf__ int32_t *)dstUbAddr, 0, distValue, mask);
        } else if constexpr (SupportBytes<T, 8>()) {
            // using b32 vst to simulate b64 vst
            MaskReg tmpMask;
            MaskReg emptyMask;
            MaskPack(tmpMask, mask);
            pintlv_b32(tmpMask, emptyMask, tmpMask, tmpMask);
            vsts(
                (RegTensor<int32_t> &)srcReg0, (RegTensor<int32_t> &)srcReg1, (__ubuf__ int32_t *)dstUbAddr, 0, distValue, tmpMask);
        } else {
            vsts(srcReg0, srcReg1, dstUbAddr, 0, distValue, mask);
        }
    }
}

// vsts dual areg
template <typename T = DefaultType, StoreDist dist, typename RegT>
__simd_callee__ inline void DataCopyImpl(__local_mem__ T *dstUbAddr, RegT &srcReg0, RegT &srcReg1, AddrReg offset,
    MaskReg &mask)
{
    using ActualT = typename RegT::ActualT;
    static_assert(std::is_same_v<T, DefaultType> || std::is_same_v<T, ActualT>, "T type is not correct!");
    static_assert(CheckRegTrait<RegT, RegTraitNumOne>(), "RegTensor only suppoort RegTraitNumOne on current device!");
    CheckStoreDist<2, dist>();
    constexpr auto distValue = std::integral_constant<::DistVST, static_cast<::DistVST>(GetStoreDist<T, dist>())>();
    if constexpr (SupportType<ActualT, fp4x2_e2m1_t, fp4x2_e1m2_t, hifloat8_t, fp8_e5m2_t, fp8_e4m3fn_t,
        int4x2_t>()) {
        vst((RegTensor<uint8_t> &)srcReg0, (RegTensor<uint8_t> &)srcReg1, (__ubuf__ uint8_t *)dstUbAddr, offset,
            distValue, mask);
    } else if constexpr (SupportType<ActualT, float>()) { // ccec no float signature
        vst((RegTensor<uint32_t> &)srcReg0, (RegTensor<uint32_t> &)srcReg1, (__ubuf__ uint32_t *)dstUbAddr, offset,
            distValue, mask);
    } else {
        static_assert(SupportBytes<ActualT, 1, 2, 4, 8>(), "DataCopy only support type b8/b16/b32/b64 on current device");
        if constexpr (std::is_same_v<T, bool>) {
            vst((RegTensor<int8_t> &)srcReg0, (RegTensor<int8_t> &)srcReg1, (__ubuf__ int8_t *)dstUbAddr,
                offset, distValue, mask);
        } else if constexpr (SupportBytes<ActualT, 4>()) {
            vst((RegTensor<int32_t> &)srcReg0, (RegTensor<int32_t> &)srcReg1, (__ubuf__ int32_t *)dstUbAddr,
                offset, distValue, mask);
        } else if constexpr (SupportBytes<T, 8>()) {
            // using b32 vst to simulate b64 vst
            MaskReg tmpMask;
            MaskReg emptyMask;
            MaskPack(tmpMask, mask);
            pintlv_b32(tmpMask, emptyMask, tmpMask, tmpMask);
            vst((RegTensor<int32_t> &)srcReg0, (RegTensor<int32_t> &)srcReg1, (__ubuf__ int32_t *)dstUbAddr,
                offset, distValue, tmpMask);
        } else {
            vst(srcReg0, srcReg1, dstUbAddr, offset, distValue, mask);
        }
    }
}

// vsldb
template <typename T = DefaultType, DataCopyMode dataMode, typename RegT>
__simd_callee__ inline void DataCopyImpl(RegT &dstReg, __local_mem__ T *srcUbAddr, uint32_t dataBlockStride, MaskReg &mask)
{
    using ActualT = typename RegT::ActualT;
    static_assert(std::is_same_v<T, DefaultType> || std::is_same_v<T, ActualT>, "T type is not correct!");
    static_assert(CheckRegTrait<RegT, RegTraitNumOne>(), "RegTensor only suppoort RegTraitNumOne on current device!");
    if constexpr (SupportType<ActualT, fp4x2_e2m1_t, fp4x2_e1m2_t, hifloat8_t, fp8_e5m2_t, fp8_e4m3fn_t,
        int4x2_t>()) {
        vsldb((RegTensor<uint8_t> &)dstReg, (__ubuf__ uint8_t *)srcUbAddr, (dataBlockStride << 16u), mask);
    } else {
        static_assert(SupportBytes<ActualT, 1, 2, 4>(), "DataCopy only support type b8/b16/b32 on current device");
        if constexpr (std::is_same_v<T, bool>) {
            vsldb((RegTensor<int8_t> &)dstReg, (__ubuf__ int8_t *)srcUbAddr, (dataBlockStride << 16u), mask);
        } else if constexpr (std::is_same_v<T, complex32>) {
            vsldb((RegTensor<int32_t> &)dstReg, (__ubuf__ int32_t *)srcUbAddr, (dataBlockStride << 16u), mask);
        } else {
            vsldb(dstReg, srcUbAddr, (dataBlockStride << 16u), mask);
        }
    }
}

template <typename T = DefaultType, DataCopyMode dataMode, PostLiteral postMode, typename RegT>
__simd_callee__ inline void DataCopyImpl(RegT &dstReg, __local_mem__ T *&srcUbAddr, uint32_t dataBlockStride,
    uint32_t repeatStride, MaskReg &mask)
{
    if constexpr (postMode == PostLiteral::POST_MODE_NORMAL) {
        DataCopyImpl<T, dataMode, RegT>(dstReg, srcUbAddr, dataBlockStride, mask);
    }  else {
        using ActualT = typename RegT::ActualT;
        static_assert(std::is_same_v<T, DefaultType> || std::is_same_v<T, ActualT>, "T type is not correct!");
        static_assert(CheckRegTrait<RegT, RegTraitNumOne>(), "RegTensor only suppoort RegTraitNumOne on current device!");
        if constexpr (SupportType<ActualT, fp4x2_e2m1_t, fp4x2_e1m2_t, hifloat8_t, fp8_e5m2_t, fp8_e4m3fn_t,
            int4x2_t>()) {
            constexpr auto postValue = std::integral_constant<::Post, static_cast<::Post>(postMode)>();
            vsldb((RegTensor<uint8_t> &)dstReg, (__ubuf__ uint8_t *&)srcUbAddr,
                (dataBlockStride << 16u) | (repeatStride & 0xFFFFU), mask, postValue);
        } else {
            static_assert(SupportBytes<ActualT, 1, 2, 4>(), "DataCopy only support type b8/b16/b32");
            constexpr auto postValue = std::integral_constant<::Post, static_cast<::Post>(postMode)>();
            if constexpr (std::is_same_v<T, bool>) {
                vsldb((RegTensor<int8_t> &)dstReg, (__ubuf__ int8_t *&)srcUbAddr,
                    (dataBlockStride << 16u) | (repeatStride & 0xFFFFU), mask, postValue);
            } else if constexpr (std::is_same_v<T, complex32>) {
                vsldb((RegTensor<int32_t> &)dstReg, (__ubuf__ int32_t *&)srcUbAddr,
                    (dataBlockStride << 16u) | (repeatStride & 0xFFFFU), mask, postValue);
            } else {
                vsldb(dstReg, srcUbAddr, (dataBlockStride << 16u) | (repeatStride & 0xFFFFU), mask, postValue);
            }
        }
    }
}

// vsstb
template <typename T = DefaultType, DataCopyMode dataMode, typename RegT>
__simd_callee__ inline void DataCopyImpl(__local_mem__ T *dstUbAddr, RegT &srcReg, uint32_t dataBlockStride, MaskReg &mask)
{
    using ActualT = typename RegT::ActualT;
    static_assert(std::is_same_v<T, DefaultType> || std::is_same_v<T, ActualT>, "T type is not correct!");
    static_assert(CheckRegTrait<RegT, RegTraitNumOne>(), "RegTensor only suppoort RegTraitNumOne on current device!");
    if constexpr (SupportType<ActualT, fp4x2_e2m1_t, fp4x2_e1m2_t, hifloat8_t, fp8_e5m2_t, fp8_e4m3fn_t,
        int4x2_t>()) {
        vsstb((RegTensor<uint8_t> &)srcReg, (__ubuf__ uint8_t *)dstUbAddr, (dataBlockStride << 16u), mask);
    } else {
        static_assert(SupportBytes<ActualT, 1, 2, 4>(), "DataCopy only support type b8/b16/b32 on current device");
        if constexpr (std::is_same_v<T, bool>) {
            vsstb((RegTensor<int8_t> &)srcReg, (__ubuf__ int8_t *)dstUbAddr, (dataBlockStride << 16u), mask);
        } else if constexpr (std::is_same_v<T, complex32>) {
            vsstb((RegTensor<int32_t> &)srcReg, (__ubuf__ int32_t *)dstUbAddr, (dataBlockStride << 16u), mask);
        } else {
            vsstb(srcReg, dstUbAddr, (dataBlockStride << 16u), mask);
        }
    }
}

template <typename T = DefaultType, DataCopyMode dataMode, PostLiteral postMode, typename RegT>
__simd_callee__ inline void DataCopyImpl(__local_mem__ T *&dstUbAddr, RegT &srcReg, uint32_t dataBlockStride,
    uint32_t repeatStride, MaskReg &mask)
{
    if constexpr (postMode == PostLiteral::POST_MODE_NORMAL) {
        DataCopyImpl<T, dataMode, RegT>(dstUbAddr, srcReg, dataBlockStride, mask);
    }  else {
        using ActualT = typename RegT::ActualT;
        static_assert(std::is_same_v<T, DefaultType> || std::is_same_v<T, ActualT>, "T type is not correct!");
        static_assert(CheckRegTrait<RegT, RegTraitNumOne>(), "RegTensor only suppoort RegTraitNumOne on current device!");
        if constexpr (SupportType<ActualT, fp4x2_e2m1_t, fp4x2_e1m2_t, hifloat8_t, fp8_e5m2_t, fp8_e4m3fn_t,
            int4x2_t>()) {
            constexpr auto postValue = std::integral_constant<::Post, static_cast<::Post>(postMode)>();
            vsstb((RegTensor<uint8_t> &)srcReg, (__ubuf__ uint8_t *&)dstUbAddr,
                (dataBlockStride << 16u) | (repeatStride & 0xFFFFU), mask, postValue);
        } else {
            static_assert(SupportBytes<ActualT, 1, 2, 4>(), "DataCopy only support type b8/b16/b32 on current device");
            constexpr auto postValue = std::integral_constant<::Post, static_cast<::Post>(postMode)>();
            if constexpr (std::is_same_v<T, bool>) {
                vsstb((RegTensor<int8_t> &)srcReg, (__ubuf__ int8_t *&)dstUbAddr,
                    (dataBlockStride << 16u) | (repeatStride & 0xFFFFU), mask, postValue);
            } else if constexpr (std::is_same_v<T, complex32>) {
                vsstb((RegTensor<int32_t> &)srcReg, (__ubuf__ int32_t *&)dstUbAddr,
                    (dataBlockStride << 16u) | (repeatStride & 0xFFFFU), mask, postValue);
            } else {
                vsstb(srcReg, dstUbAddr, (dataBlockStride << 16u) | (repeatStride & 0xFFFFU), mask, postValue);
            }
        }
    }
}

// vldas/vldus
template <typename T> __simd_callee__ inline void DataCopyUnAlignPreImpl(UnalignReg &ureg, __local_mem__ T *srcUbAddr)
{
    static_assert(SupportBytes<T, 1, 2, 4, 8>(),
        "DataCopyUnAlignPre only support type b8/b16/b32/b64 on current device");
    if constexpr (sizeof(T) == 8) {
        vldas(ureg, (__local_mem__ uint32_t *&)srcUbAddr);
    } else {
        if constexpr (std::is_same_v<T, bool>) {
            vldas(ureg, (__ubuf__ int8_t *)srcUbAddr);
        } else if constexpr (SupportBytes<T, 4>()) {
            vldas(ureg, (__ubuf__ int32_t *)srcUbAddr);
        } else {
            vldas(ureg, srcUbAddr);
        }
    }
}

template <typename T = DefaultType, PostLiteral postMode = PostLiteral::POST_MODE_UPDATE, typename RegT>
__simd_callee__ inline void DataCopyUnAlignImpl(RegT &dstReg, UnalignReg &ureg, __local_mem__ T *&srcUbAddr, uint32_t stride)
{
    using ActualT = typename RegT::ActualT;
    static_assert(std::is_same_v<T, DefaultType> || std::is_same_v<T, ActualT>, "T type is not correct!");
    static_assert(SupportEnum<postMode, PostLiteral::POST_MODE_UPDATE>(),
        "DataCopyUnAlign only support update mode when load from local memory!");
    static_assert(SupportBytes<ActualT, 1, 2, 4, 8>(),
        "DataCopyUnAlign only support type b8/b16/b32/b64 on current device");
    constexpr auto postValue = std::integral_constant<::Post, static_cast<::Post>(postMode)>();
    if constexpr (SupportBytes<ActualT, 8>()) {
        if constexpr (CheckRegTrait<RegT, RegTraitNumOne>()) {
            vldus((RegTensor<uint32_t> &)dstReg, ureg, (__local_mem__ uint32_t *&)srcUbAddr, stride * 2, postValue);
        } else if constexpr (CheckRegTrait<RegT, RegTraitNumTwo>()) {
            RegTensor<uint32_t> tmp1;
            RegTensor<uint32_t> tmp2;
            constexpr uint32_t one_repeat_num = VECTOR_REG_WIDTH / sizeof(ActualT);
            uint32_t tmpStride1 = (stride > one_repeat_num) ? one_repeat_num : stride;
            vldus(tmp1, ureg, (__local_mem__ uint32_t *&)srcUbAddr, tmpStride1 * 2, postValue);
            uint32_t tmpStride2 = (stride > one_repeat_num) ? stride - one_repeat_num : 0;
            vldus(tmp2, ureg, (__local_mem__ uint32_t *&)srcUbAddr, tmpStride2 * 2, postValue);
            DeInterleave((RegTensor<uint32_t> &)dstReg.reg[0], (RegTensor<uint32_t> &)dstReg.reg[1], tmp1, tmp2);
        }
    } else {
        if constexpr(SupportType<ActualT, complex32>() && (CheckRegTrait<RegT, RegTraitNumTwo>())) {
            RegTensor<uint16_t> tmp1;
            RegTensor<uint16_t> tmp2;
            constexpr uint32_t one_repeat_num = VECTOR_REG_WIDTH / sizeof(ActualT);
            uint32_t tmpStride1 = (stride > one_repeat_num) ? one_repeat_num : stride;
            vldus(tmp1, ureg, (__local_mem__ uint16_t *&)srcUbAddr, tmpStride1 * 2, postValue);
            uint32_t tmpStride2 = (stride > one_repeat_num) ? stride - one_repeat_num : 0;
            vldus(tmp2, ureg, (__local_mem__ uint16_t *&)srcUbAddr, tmpStride2 * 2, postValue);
            DeInterleave((RegTensor<uint16_t> &)dstReg.reg[0], (RegTensor<uint16_t> &)dstReg.reg[1], tmp1, tmp2);
        } else {
            if constexpr (std::is_same_v<T, bool>) {
                vldus((RegTensor<int8_t> &)dstReg, ureg, (__ubuf__ int8_t *&)srcUbAddr, stride, postValue);
            } else if constexpr (SupportBytes<ActualT, 4>()) {
                vldus((RegTensor<int32_t> &)dstReg, ureg, (__ubuf__ int32_t *&)srcUbAddr, stride, postValue);
            } else {
                vldus(dstReg, ureg, srcUbAddr, stride, postValue);
            }
        }
    }
}

template <typename T = DefaultType, typename RegT>
__simd_callee__ inline void DataCopyUnAlignImpl(RegT &dstReg, UnalignReg &ureg, __local_mem__ T *srcUbAddr)
{
    using ActualT = typename RegT::ActualT;
    static_assert(std::is_same_v<T, DefaultType> || std::is_same_v<T, ActualT>, "T type is not correct!");
    static_assert(SupportBytes<ActualT, 1, 2, 4, 8>(),
        "DataCopyUnAlign only support type b8/b16/b32/b64 on current device");
    if constexpr (std::is_same_v<T, bool>) {
        vldus((RegTensor<int8_t> &)dstReg, ureg, (__ubuf__ int8_t *)srcUbAddr);
    } else if constexpr (SupportBytes<T, 8>()) {
        vldus((RegTensor<int64_t> &)dstReg, ureg, (__ubuf__ int64_t *)srcUbAddr);
    } else if constexpr (SupportBytes<T, 4>()) {
        vldus((RegTensor<int32_t> &)dstReg, ureg, (__ubuf__ int32_t *)srcUbAddr);
    } else {
        vldus(dstReg, ureg, srcUbAddr);
    }
}

// vlda/vldu
template <typename T>
__simd_callee__ inline void DataCopyUnAlignPreImpl(UnalignReg &ureg, __local_mem__ T *srcUbAddr, AddrReg &areg)
{
    static_assert(SupportBytes<T, 1, 2, 4, 8>(),
        "DataCopyUnAlignPre only support type b8/b16/b32/b64 on current device");
    if constexpr (std::is_same_v<T, bool>) {
        vlda(ureg, (__ubuf__ int8_t *)srcUbAddr, areg);
    } else if constexpr (SupportBytes<T, 8>()) {
        vlda(ureg, (__ubuf__ int32_t *)srcUbAddr, areg);
    } else if constexpr (SupportBytes<T, 4>()) {
        vlda(ureg, (__ubuf__ int32_t *)srcUbAddr, areg);
    } else {
        vlda(ureg, srcUbAddr, areg);
    }
}

template <typename T = DefaultType, typename RegT>
__simd_callee__ inline void DataCopyUnAlignImpl(RegT &dstReg, UnalignReg &ureg, __local_mem__ T *&srcUbAddr, AddrReg &areg,
    uint32_t inc)
{
    using ActualT = typename RegT::ActualT;
    static_assert(std::is_same_v<T, DefaultType> || std::is_same_v<T, ActualT>, "T type is not correct!");
    static_assert(CheckRegTrait<RegT, RegTraitNumOne>(), "RegTensor only suppoort RegTraitNumOne on current device!");
    static_assert(SupportBytes<ActualT, 1, 2, 4, 8>(),
        "DataCopyUnAlign only support type b8/b16/b32/b64 on current device");
    if constexpr (std::is_same_v<T, bool>) {
        vldu((RegTensor<int8_t> &)dstReg, ureg, areg, (__ubuf__ int8_t *&)srcUbAddr, inc);
    } else if constexpr (SupportBytes<T, 8>()) {
        vldu((RegTensor<int32_t> &)dstReg, ureg, areg, (__ubuf__ int32_t *&)srcUbAddr, inc);
    } else if constexpr (SupportBytes<T, 4>()) {
        vldu((RegTensor<int32_t> &)dstReg, ureg, areg, (__ubuf__ int32_t *&)srcUbAddr, inc);
    } else {
        vldu(dstReg, ureg, areg, srcUbAddr, inc);
    }
}

// vstus/vstas
template <typename T = DefaultType, PostLiteral postMode = PostLiteral::POST_MODE_UPDATE, typename RegT>
__simd_callee__ inline void DataCopyUnAlignImpl(__local_mem__ T *&dstUbAddr, RegT &srcReg, UnalignReg &ureg,
    uint32_t postUpdateStride)
{
    using ActualT = typename RegT::ActualT;
    static_assert(std::is_same_v<T, DefaultType> || std::is_same_v<T, ActualT>, "T type is not correct!");
    static_assert(SupportBytes<ActualT, 1, 2, 4, 8>(),
        "DataCopyUnAlign only support type b8/b16/b32/b64 on current device");
    constexpr auto postValue = std::integral_constant<::Post, static_cast<::Post>(postMode)>();
    if constexpr (sizeof(ActualT) == 8) {
        if constexpr (CheckRegTrait<RegT, RegTraitNumOne>()) {
            vstus(ureg, postUpdateStride * 2, (RegTensor<uint32_t> &)srcReg, (__local_mem__ uint32_t *&)dstUbAddr,
                postValue);
        } else if constexpr (CheckRegTrait<RegT, RegTraitNumTwo>()) {
            RegTensor<uint32_t> tmp1;
            RegTensor<uint32_t> tmp2;
            Interleave(tmp1, tmp2, (RegTensor<uint32_t> &)srcReg.reg[0], (RegTensor<uint32_t> &)srcReg.reg[1]);
            constexpr uint32_t one_repeat_num = VECTOR_REG_WIDTH / sizeof(ActualT);
            uint32_t tmpStride1 = (postUpdateStride > one_repeat_num) ? one_repeat_num : postUpdateStride;
            vstus(ureg, tmpStride1 * 2, tmp1, (__local_mem__ uint32_t *&)dstUbAddr, postValue);
            uint32_t tmpStride2 = (postUpdateStride > one_repeat_num) ? (postUpdateStride - one_repeat_num) : 0;
            vstus(ureg, tmpStride2 * 2, tmp2, (__local_mem__ uint32_t *&)dstUbAddr, postValue);
        }
    } else {
        if constexpr(SupportType<ActualT, complex32>() && (CheckRegTrait<RegT, RegTraitNumTwo>())) {
            RegTensor<uint16_t> tmp1;
            RegTensor<uint16_t> tmp2;
            Interleave(tmp1, tmp2, (RegTensor<uint16_t> &)srcReg.reg[0], (RegTensor<uint16_t> &)srcReg.reg[1]);
            constexpr uint32_t one_repeat_num = VECTOR_REG_WIDTH / sizeof(ActualT);
            uint32_t tmpStride1 = (postUpdateStride > one_repeat_num) ? one_repeat_num : postUpdateStride;
            vstus(ureg, tmpStride1 * 2, tmp1, (__local_mem__ uint16_t *&)dstUbAddr, postValue);
            uint32_t tmpStride2 = (postUpdateStride > one_repeat_num) ? (postUpdateStride - one_repeat_num) : 0;
            vstus(ureg, tmpStride2 * 2, tmp2, (__local_mem__ uint16_t *&)dstUbAddr, postValue);
        } else {
            if constexpr (std::is_same_v<T, bool>) {
                vstus(ureg, postUpdateStride, (RegTensor<int8_t> &)srcReg, (__ubuf__ int8_t *&)dstUbAddr, postValue);
            } else if constexpr (SupportBytes<T, 4>()) {
                vstus(ureg, postUpdateStride, (RegTensor<int32_t> &)srcReg, (__ubuf__ int32_t *&)dstUbAddr, postValue);
            } else {
                vstus(ureg, postUpdateStride, srcReg, dstUbAddr, postValue);
            }
        }
    }
}

template <typename T, PostLiteral postMode = PostLiteral::POST_MODE_UPDATE>
__simd_callee__ inline void DataCopyUnAlignPostImpl(__local_mem__ T *&dstUbAddr, UnalignReg &ureg, int32_t postUpdateStride)
{
    static_assert(SupportBytes<T, 1, 2, 4, 8>(),
        "DataCopyUnAlignPost only support type b8/b16/b32/b64 on current device");
    if constexpr (sizeof(T) == 8) {
        if constexpr (postMode == PostLiteral::POST_MODE_UPDATE) {
            vstas(ureg, (__local_mem__ uint32_t *&)dstUbAddr, postUpdateStride * 2, POST_UPDATE);
        } else {
            vstas(ureg, (__local_mem__ uint32_t *&)dstUbAddr, postUpdateStride * 2);
        }
    } else {
        if constexpr (postMode == PostLiteral::POST_MODE_UPDATE) {
            if constexpr (std::is_same_v<T, bool>) {
                vstas(ureg, (__ubuf__ int8_t *&)dstUbAddr, postUpdateStride, POST_UPDATE);
            } else if constexpr (SupportBytes<T, 4>()) {
                vstas(ureg, (__ubuf__ int32_t *&)dstUbAddr, postUpdateStride, POST_UPDATE);
            } else {
                vstas(ureg, dstUbAddr, postUpdateStride, POST_UPDATE);
            }
        } else {
            if constexpr (std::is_same_v<T, bool>) {
                vstas(ureg, (__ubuf__ int8_t *&)dstUbAddr, postUpdateStride);
            } else if constexpr (SupportBytes<T, 4>()) {
                vstas(ureg, (__ubuf__ int32_t *&)dstUbAddr, postUpdateStride);
            } else {
                vstas(ureg, dstUbAddr, postUpdateStride);
            }
        }
    }
}

// vstu/vsta
template <typename T = DefaultType, PostLiteral postMode = PostLiteral::POST_MODE_UPDATE, typename RegT>
__simd_callee__ inline void DataCopyUnAlignImpl(__local_mem__ T *&dstUbAddr, RegT &srcReg, UnalignReg &ureg, AddrReg &areg)
{
    using ActualT = typename RegT::ActualT;
    static_assert(std::is_same_v<T, DefaultType> || std::is_same_v<T, ActualT>, "T type is not correct!");
    static_assert(CheckRegTrait<RegT, RegTraitNumOne>(), "RegTensor only suppoort RegTraitNumOne on current device!");
    static_assert(SupportBytes<ActualT, 1, 2, 4, 8>(), "only support type b8/b16/b32/b64 on current device");
    constexpr auto postValue = std::integral_constant<::Post, static_cast<::Post>(postMode)>();
    if constexpr (std::is_same_v<T, bool>) {
        vstu(ureg, areg, (RegTensor<int8_t> &)srcReg, (__ubuf__ int8_t *&)dstUbAddr, postValue);
    } else if constexpr (SupportBytes<T, 4>()) {
        vstu(ureg, areg, (RegTensor<int32_t> &)srcReg, (__ubuf__ int32_t *&)dstUbAddr, postValue);
    } else if constexpr (SupportBytes<T, 8>()) {
        vstu(ureg, areg, (RegTensor<int32_t> &)srcReg, (__ubuf__ int32_t *&)dstUbAddr, postValue);
    } else {
        vstu(ureg, areg, srcReg, dstUbAddr, postValue);
    }
}

template <typename T>
__simd_callee__ inline void DataCopyUnAlignPostImpl(__local_mem__ T *&dstUbAddr, UnalignReg &ureg, AddrReg &areg)
{
    static_assert(SupportBytes<T, 1, 2, 4, 8>(), "only support type b8/b16/b32/b64 on current device");
    if constexpr (std::is_same_v<T, bool>) {
        vsta(ureg, (__ubuf__ int8_t *&)dstUbAddr, areg);
    } else if constexpr (SupportBytes<T, 4>()) {
        vsta(ureg, (__ubuf__ int32_t *&)dstUbAddr, areg);
    } else if constexpr (SupportBytes<T, 8>()) {
        vsta(ureg, (__ubuf__ int32_t *&)dstUbAddr, areg);
    } else {
        vsta(ureg, dstUbAddr, areg);
    }
}

// vstur/vstar
template <typename T = DefaultType, PostLiteral postMode = PostLiteral::POST_MODE_UPDATE, typename RegT>
__simd_callee__ inline void DataCopyUnAlignImpl(__local_mem__ T *dstUbAddr, RegT &srcReg, UnalignReg &ureg)
{
    using ActualT = typename RegT::ActualT;
    static_assert(std::is_same_v<T, DefaultType> || std::is_same_v<T, ActualT>, "T type is not correct!");
    static_assert(SupportBytes<ActualT, 1, 2, 4, 8>(), "only support type b8/b16/b32/b64 on current device");
    static_assert(CheckRegTrait<RegT, RegTraitNumOne>(), "RegTensor only support RegTraitNumOne on current device!");
    constexpr auto postValue = std::integral_constant<::Post, static_cast<::Post>(postMode)>();
    if constexpr (std::is_same_v<T, bool>) {
        vstur(ureg, (RegTensor<int8_t> &)srcReg, (__ubuf__ int8_t *)dstUbAddr, postValue);
    } else if constexpr (SupportBytes<T, 4>()) {
        vstur(ureg, (RegTensor<int32_t> &)srcReg, (__ubuf__ int32_t *)dstUbAddr, postValue);
    } else if constexpr (SupportBytes<T, 8>()) {
        vstur(ureg, (RegTensor<int64_t> &)srcReg, (__ubuf__ int64_t *)dstUbAddr, postValue);
    } else {
        vstur(ureg, srcReg, dstUbAddr, postValue);
    }
}

template <typename T> __simd_callee__ inline void DataCopyUnAlignPostImpl(__local_mem__ T *dstUbAddr, UnalignReg &ureg)
{
    static_assert(SupportBytes<T, 1, 2, 4, 8>(), "only support type b8/b16/b32/b64 on current device");
    if constexpr (std::is_same_v<T, bool>) {
        vstar(ureg, (__ubuf__ int8_t *)dstUbAddr);
    } else if constexpr (SupportBytes<T, 4>()) {
        vstar(ureg, (__ubuf__ int32_t *)dstUbAddr);
    } else if constexpr (SupportBytes<T, 8>()) {
        vstar(ureg, (__ubuf__ int64_t *)dstUbAddr);
    } else {
        vstar(ureg, dstUbAddr);
    }
}

template <typename DstT = DefaultType, typename SrcT, typename IndexT = DefaultType, typename RegDstT,
    typename RegIndexT>
__simd_callee__ inline void DataCopyGatherB64Impl(
    RegDstT &dstReg, __local_mem__ SrcT *baseAddr, RegIndexT &index, MaskReg &mask)
{
    // index u32
    if constexpr (CheckRegTrait<RegDstT, RegTraitNumOne>()) {
        MaskReg dstMask;
        RegTensor<uint32_t> oddIndex;
        RegTensor<uint32_t> evenIndex;
        RegTensor<uint32_t> oddReg;
        RegTensor<uint32_t> evenReg;
        RegTensor<uint32_t> tmpReg;
        MaskPack(dstMask, mask);
        MaskReg lowerMask = CreateMask<uint32_t, MaskPattern::VL32>();
        MaskReg preg = CreateMask<uint32_t, MaskPattern::ALL>();
        MaskAnd(dstMask, dstMask, lowerMask, preg);
        Muls(oddIndex, index, uint32_t(2), dstMask);
        Adds(evenIndex, oddIndex, uint32_t(1), dstMask);
        vgather2(oddReg, (__ubuf__ uint32_t *)baseAddr, oddIndex, dstMask);
        vgather2(evenReg, (__ubuf__ uint32_t *)baseAddr, evenIndex, dstMask);
        Interleave((RegTensor<uint32_t> &)dstReg, tmpReg, oddReg, evenReg);
    } else {
        RegTensor<uint32_t> oddIndex;
        RegTensor<uint32_t> evenIndex;
        Muls(oddIndex, index, uint32_t(2), mask);
        Adds(evenIndex, oddIndex, uint32_t(1), mask);
        vgather2((RegTensor<uint32_t> &)dstReg.reg[0], (__ubuf__ uint32_t *)baseAddr, oddIndex, mask);
        vgather2((RegTensor<uint32_t> &)dstReg.reg[1], (__ubuf__ uint32_t *)baseAddr, evenIndex, mask);
    }
}

// vgather2
template <typename DstT = DefaultType, typename SrcT, typename IndexT = DefaultType, typename RegDstT,
    typename RegIndexT>
__simd_callee__ inline void DataCopyGatherImpl(
    RegDstT &dstReg, __local_mem__ SrcT *baseAddr, RegIndexT &index, MaskReg &mask)
{
    using ActualDstT = typename RegDstT::ActualT;
    using ActualIndexT = typename RegIndexT::ActualT;
    static_assert(std::is_same_v<DstT, DefaultType> || std::is_same_v<DstT, ActualDstT>, "DstT type is not correct!");
    static_assert(
        std::is_same_v<IndexT, DefaultType> || std::is_same_v<IndexT, ActualIndexT>, "IndexT type is not correct!");
    static_assert((sizeof(SrcT) == 1 && sizeof(ActualDstT) == 2 && std::is_same_v<ActualIndexT, uint16_t>) ||
                      (sizeof(SrcT) == 2 && sizeof(ActualDstT) == 2 && std::is_same_v<ActualIndexT, uint16_t>) ||
                      (sizeof(SrcT) == 4 && sizeof(ActualDstT) == 4 && std::is_same_v<ActualIndexT, uint32_t>) ||
                      (sizeof(SrcT) == 8 && sizeof(ActualDstT) == 8 && SupportType<ActualIndexT, uint32_t, uint64_t>()),
        "DataCopyGather only support src data type b8/b16/b32/b64 with dst type is b16/b16/b32/b64 respectively and "
        "each index type is u16/u16/u32/(u32/u64) respectively on current device");
    // when index RegIndexT<b64, 1> only 32 element valid not support RegDstT<b64, 2> mode
    static_assert(!(sizeof(SrcT) == 8 && std::is_same_v<ActualIndexT, uint64_t> &&
                      CheckRegTrait<RegIndexT, RegTraitNumOne>() && CheckRegTrait<RegDstT, RegTraitNumTwo>()),
        "current data type is not supported on current device!");

    if constexpr (sizeof(SrcT) == 1 && sizeof(ActualDstT) == 2) {
        vgather2((vector_s16 &)dstReg, (__ubuf__ int8_t *)baseAddr, index, mask);
    } else if constexpr (sizeof(SrcT) == 2 && sizeof(ActualDstT) == 2) {
        vgather2((vector_s16 &)dstReg, (__ubuf__ int16_t *)baseAddr, index, mask);
    } else if constexpr (sizeof(SrcT) == 4 && sizeof(ActualDstT) == 4) {
        vgather2((vector_s32 &)dstReg, (__ubuf__ int32_t *)baseAddr, index, mask);
    } else {
        if constexpr (std::is_same_v<ActualIndexT, uint32_t>) {
            DataCopyGatherB64Impl(dstReg, baseAddr, index, mask);
        } else if constexpr (std::is_same_v<ActualIndexT, uint64_t>) {
            if constexpr (CheckRegTrait<RegIndexT, RegTraitNumOne>() && CheckRegTrait<RegDstT, RegTraitNumOne>()) {
                RegTensor<uint32_t> lowIndex;
                RegTensor<uint32_t> highIndex;
                DeInterleave(lowIndex, highIndex, (RegTensor<uint32_t> &)index, (RegTensor<uint32_t> &)index);
                DataCopyGatherB64Impl(dstReg, baseAddr, lowIndex, mask);
            } else if constexpr ((CheckRegTrait<RegIndexT, RegTraitNumTwo>() &&
                                     CheckRegTrait<RegDstT, RegTraitNumOne>()) ||
                                 (CheckRegTrait<RegIndexT, RegTraitNumTwo>() &&
                                     CheckRegTrait<RegDstT, RegTraitNumTwo>())) {
                DataCopyGatherB64Impl(dstReg, baseAddr, (RegTensor<uint32_t> &)index.reg[0], mask);
            }
        }
    }
}

// vgatherb
template <typename T = DefaultType, typename RegT, typename RegIndexT>
__simd_callee__ inline void DataCopyGatherBImpl(RegT &dstReg, __local_mem__ T *baseAddr, RegIndexT &index, MaskReg &mask)
{
    using ActualT = typename RegT::ActualT;
    using ActualIndexT = typename RegIndexT::ActualT;
    static_assert(std::is_same_v<T, DefaultType> || std::is_same_v<T, ActualT>, "T type is not correct!");
    static_assert(std::is_same_v<ActualIndexT, uint32_t>, "IndexT type is not correct!");
    static_assert(CheckRegTrait<RegT, RegTraitNumOne>(), "RegTensor only suppoort RegTraitNumOne on current device!");
    static_assert(CheckRegTrait<RegIndexT, RegTraitNumOne>(),
        "RegTensor only suppoort RegTraitNumOne on current device!");
    static_assert(SupportBytes<ActualT, 1, 2, 4, 8>(),
        "DataCopyGatherB only support src & dst datatype b8/b16/b32/b64 on current device");
    if constexpr (sizeof(ActualT) == 1) {
        vgatherb((vector_s8 &)dstReg, (__ubuf__ int8_t *)baseAddr, index, mask);
    } else if constexpr (sizeof(ActualT) == 2) {
        vgatherb((vector_s16 &)dstReg, (__ubuf__ int16_t *)baseAddr, index, mask);
    } else if constexpr (sizeof(ActualT) == 4) {
        vgatherb((vector_s32 &)dstReg, (__ubuf__ int32_t *)baseAddr, index, mask);
    } else {
        vgatherb((vector_s64 &)dstReg, (__ubuf__ int64_t *)baseAddr, index, mask);
    }
}

template <typename T = DefaultType, typename IndexT = DefaultType, typename RegT, typename RegIndexT>
__simd_callee__ inline void DataCopyScatterB64Impl(__local_mem__ T *baseAddr, RegT &srcReg, RegIndexT &index, MaskReg &mask)
{
    // index b32
    if constexpr (CheckRegTrait<RegT, RegTraitNumOne>()) {
        MaskReg dstMask;
        RegTensor<uint32_t> oddIndex;
        RegTensor<uint32_t> evenIndex;
        RegTensor<uint32_t> oddReg;
        RegTensor<uint32_t> evenReg;
        RegTensor<uint32_t> dstReg0;
        RegTensor<uint32_t> dstReg1;
        MaskPack(dstMask, mask);
        MaskReg lowerMask = CreateMask<uint32_t, MaskPattern::VL32>();
        MaskReg preg = CreateMask<uint32_t, MaskPattern::ALL>();
        MaskAnd(dstMask, dstMask, lowerMask, preg);
        Muls(oddIndex, index, uint32_t(2), dstMask);
        Adds(evenIndex, oddIndex, uint32_t(1), dstMask);
        DeInterleave(dstReg0, dstReg1, (RegTensor<uint32_t> &)srcReg, (RegTensor<uint32_t> &)srcReg);
        vscatter(dstReg0, (__ubuf__ uint32_t *)baseAddr, oddIndex, dstMask);
        vscatter(dstReg1, (__ubuf__ uint32_t *)baseAddr, evenIndex, dstMask);
    } else {
        RegTensor<uint32_t> oddIndex;
        RegTensor<uint32_t> evenIndex;
        Muls(oddIndex, index, uint32_t(2), mask);
        Adds(evenIndex, oddIndex, uint32_t(1), mask);
        vscatter((RegTensor<uint32_t> &)srcReg.reg[0], (__ubuf__ uint32_t *)baseAddr, oddIndex, mask);
        vscatter((RegTensor<uint32_t> &)srcReg.reg[1], (__ubuf__ uint32_t *)baseAddr, evenIndex, mask);
    }
}

// vscatter
template <typename T = DefaultType, typename IndexT = DefaultType, typename RegT, typename RegIndexT>
__simd_callee__ inline void DataCopyScatterImpl(__local_mem__ T *baseAddr, RegT &srcReg, RegIndexT &index, MaskReg &mask)
{
    using ActualT = typename RegT::ActualT;
    using ActualIndexT = typename RegIndexT::ActualT;
    static_assert(std::is_same_v<T, DefaultType> || std::is_same_v<T, ActualT>, "T type is not correct!");
    static_assert(
        std::is_same_v<IndexT, DefaultType> || std::is_same_v<IndexT, ActualIndexT>, "IndexT type is not correct!");
    static_assert((sizeof(ActualT) == 1 && std::is_same_v<ActualIndexT, uint16_t>) ||
                      (sizeof(ActualT) == 2 && std::is_same_v<ActualIndexT, uint16_t>) ||
                      (sizeof(ActualT) == 4 && std::is_same_v<ActualIndexT, uint32_t>) ||
                      (sizeof(ActualT) == 8 && SupportType<ActualIndexT, uint32_t, uint64_t>()),
        "DataCopyScatter only support data type b8/b16/b32/b64"
        "with each index type is u16/u16/u32/(u32/u64) respectively on current device");
    // when index RegIndexT<b64, 1> only 32 element valid not support RegT<b64, 2> mode
    static_assert(!(sizeof(ActualT) == 8 && std::is_same_v<ActualIndexT, uint64_t> &&
                      CheckRegTrait<RegT, RegTraitNumTwo>() && CheckRegTrait<RegIndexT, RegTraitNumOne>()),
        "current data type is not supported on current device!");
    if constexpr (sizeof(ActualT) == 8) {
        if constexpr (std::is_same_v<ActualIndexT, uint32_t>) {
            DataCopyScatterB64Impl(baseAddr, srcReg, index, mask);
        } else if constexpr (std::is_same_v<ActualIndexT, uint64_t>) {
            if constexpr (CheckRegTrait<RegT, RegTraitNumOne>() && CheckRegTrait<RegIndexT, RegTraitNumOne>()) {
                RegTensor<uint32_t> lowIndex;
                RegTensor<uint32_t> highIndex;
                DeInterleave(lowIndex, highIndex, (RegTensor<uint32_t> &)index, (RegTensor<uint32_t> &)index);
                DataCopyScatterB64Impl(baseAddr, srcReg, lowIndex, mask);
            } else if constexpr ((CheckRegTrait<RegT, RegTraitNumOne>() &&
                                     CheckRegTrait<RegIndexT, RegTraitNumTwo>()) ||
                                 (CheckRegTrait<RegT, RegTraitNumTwo>() &&
                                     CheckRegTrait<RegIndexT, RegTraitNumTwo>())) {
                DataCopyScatterB64Impl(baseAddr, srcReg, (RegTensor<uint32_t> &)index.reg[0], mask);
            }
        }
    } else {
        vscatter(srcReg, baseAddr, index, mask);
    }
}

// pld
template <typename T, MaskDist dist = MaskDist::DIST_NORM>
__simd_callee__ inline void DataCopyImpl(MaskReg &mask, __local_mem__ T *srcUbAddr, AddrReg offset)
{
    static_assert(SupportBytes<T, 1, 2, 4, 8>(), "DataCopy only support type b8/b16/b32/b64 on current device");
    static_assert(SupportEnum<dist, MaskDist::DIST_NORM, MaskDist::DIST_US, MaskDist::DIST_DS>(),
        "DataCopy not support this dist on current device");
    constexpr auto distValue = std::integral_constant<::Dist, static_cast<::Dist>(dist)>();
    pld(mask, (__ubuf__ uint32_t *)srcUbAddr, offset, distValue);
}

// plds
template <typename T, MaskDist dist = MaskDist::DIST_NORM>
__simd_callee__ inline void DataCopyImpl(MaskReg &mask, __local_mem__ T *srcUbAddr)
{
    static_assert(SupportBytes<T, 1, 2, 4, 8>(), "DataCopy only support type b8/b16/b32/b64 on current device");
    static_assert(SupportEnum<dist, MaskDist::DIST_NORM, MaskDist::DIST_US, MaskDist::DIST_DS>(),
        "DataCopy not support this dist on current device");
    constexpr auto distValue = std::integral_constant<::Dist, static_cast<::Dist>(dist)>();
    plds(mask, (__ubuf__ uint32_t *)srcUbAddr, 0, distValue);
}

template <typename T, PostLiteral postMode, MaskDist dist = MaskDist::DIST_NORM>
__simd_callee__ inline void DataCopyImpl(MaskReg &mask, __local_mem__ T *&srcUbAddr, int32_t offset)
{
    static_assert(SupportBytes<T, 1, 2, 4, 8>(), "DataCopy only support type b8/b16/b32/b64 on current device");
    static_assert(SupportEnum<dist, MaskDist::DIST_NORM, MaskDist::DIST_US, MaskDist::DIST_DS>(),
        "DataCopy not support this dist on current device");
    constexpr auto distValue = std::integral_constant<::Dist, static_cast<::Dist>(dist)>();
    constexpr auto postValue = std::integral_constant<::Post, static_cast<::Post>(postMode)>();
    plds(mask, (__ubuf__ uint32_t *&)srcUbAddr, offset, distValue, postValue);
}

// pst
template <typename T, MaskDist dist = MaskDist::DIST_NORM>
__simd_callee__ inline void DataCopyImpl(__local_mem__ T *dstUbAddr, MaskReg &mask, AddrReg offset)
{
    static_assert(SupportBytes<T, 1, 2, 4, 8>(), "DataCopy only support type b8/b16/b32/b64 on current device");
    static_assert(SupportEnum<dist, MaskDist::DIST_NORM, MaskDist::DIST_PACK>(),
        "DataCopy not support this dist on current device");
    constexpr auto distValue = std::integral_constant<::Dist, static_cast<::Dist>(dist)>();
    pst(mask, (__ubuf__ uint32_t *)dstUbAddr, offset, distValue);
}

// psts
template <typename T, MaskDist dist = MaskDist::DIST_NORM>
__simd_callee__ inline void DataCopyImpl(__local_mem__ T *dstUbAddr, MaskReg &mask)
{
    static_assert(SupportBytes<T, 1, 2, 4, 8>(), "DataCopy only support type b8/b16/b32/b64 on current device");
    static_assert(SupportEnum<dist, MaskDist::DIST_NORM, MaskDist::DIST_PACK>(),
        "DataCopy not support this dist on current device");
    constexpr auto distValue = std::integral_constant<::Dist, static_cast<::Dist>(dist)>();
    psts(mask, (__ubuf__ uint32_t *)dstUbAddr, 0, distValue);
}

template <typename T, PostLiteral postMode, MaskDist dist = MaskDist::DIST_NORM>
__simd_callee__ inline void DataCopyImpl(__local_mem__ T *&dstUbAddr, MaskReg &mask, int32_t offset)
{
    static_assert(SupportBytes<T, 1, 2, 4, 8>(), "DataCopy only support type b8/b16/b32/b64 on current device");
    static_assert(SupportEnum<dist, MaskDist::DIST_NORM, MaskDist::DIST_PACK>(),
        "DataCopy not support this dist on current device");
    constexpr auto distValue = std::integral_constant<::Dist, static_cast<::Dist>(dist)>();
    constexpr auto postValue = std::integral_constant<::Post, static_cast<::Post>(postMode)>();
    psts(mask, (__ubuf__ uint32_t *&)dstUbAddr, offset, distValue, postValue);
}

template <typename T>
__simd_callee__ inline void DataCopyUnAlignImpl(__local_mem__ T *&dstUbAddr, MaskReg &mask, UnalignReg &ureg)
{
    static_assert(SupportBytes<T, 2, 4>(), "DataCopy only support type b16/b32 on current device");
    if constexpr (sizeof(T) == 2) {
        pstu(ureg, mask, (__ubuf__ uint16_t *&)dstUbAddr);
    } else if constexpr (sizeof(T) == 4) {
        pstu(ureg, mask, (__ubuf__ uint32_t *&)dstUbAddr);
    }
}
} // namespace MicroAPI
} // namespace AscendC
#endif // ASCENDC_MODULE_MICRO_DATACOPY_IMPL_H
