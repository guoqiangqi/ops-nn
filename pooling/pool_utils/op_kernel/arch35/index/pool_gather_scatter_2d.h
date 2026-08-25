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
 * \file pool_gather_scatter_2d.h
 * \brief Gather/scatter index generation and fast division for 2D pooling operators
 */
#ifndef POOL_GATHER_SCATTER_2D_H_
#define POOL_GATHER_SCATTER_2D_H_

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"

namespace PoolCommon {

using namespace AscendC;

/*!
 * \brief Map unsigned integer type to signed VCI register type
 */
template <typename T>
struct VciTypeGet {
    using type = typename std::conditional<
        std::is_same<T, uint32_t>::value, int32_t,
        typename std::conditional<
            std::is_same<T, uint16_t>::value, int16_t,
            typename std::conditional<std::is_same<T, uint64_t>::value, int64_t, T>::type>::type>::type;
};

/*!
 * \brief Fast integer division using magic number multiplication
 */
__aicore__ inline void FastDivImpl(Reg::RegTensor<uint32_t>& res, Reg::RegTensor<uint32_t>& src,
                                   Reg::RegTensor<uint32_t>& magic, int16_t shift, Reg::MaskReg& mask)
{
    Reg::RegTensor<uint32_t> tmp;
    Reg::Mull(tmp, res, src, magic, mask);
    Reg::Add(tmp, src, res, mask);
    Reg::ShiftRights(res, tmp, shift, mask);
}

/*!
 * \brief Generate scatter index for 2D pooling (NCHW)
 * \tparam U Index type
 * \tparam SingleRow If true, generate sequential indices; false for 2D decomposition
 */
template <typename U, bool SingleRow>
__aicore__ inline void GenScatterIndex(uint32_t wIn, uint32_t wInDst, LocalTensor<U>& indexLocal)
{
    auto dstAddr = (__ubuf__ U*)indexLocal.GetPhyAddr();
    __VEC_SCOPE__
    {
        using regType = typename VciTypeGet<U>::type;
        Reg::RegTensor<U> v0;
        Reg::RegTensor<U> v1;
        Reg::RegTensor<U> v2;
        Reg::RegTensor<U> vd0;
        Reg::RegTensor<U> vd1;
        Reg::RegTensor<U> vd2;
        Reg::RegTensor<U> vd3;
        Reg::RegTensor<U> vd4;
        Reg::RegTensor<U> vd5;
        Reg::MaskReg p0 = Reg::CreateMask<U, Reg::MaskPattern::ALL>();
        Reg::Arange((Reg::RegTensor<regType>&)v0, 0);
        if constexpr (SingleRow) {
            Reg::StoreAlign(dstAddr, v0, p0);
        } else {
            Reg::Duplicate(v1, (U)wIn, p0);
            Reg::Duplicate(v2, (U)wInDst, p0);
            Reg::Div(vd1, v0, v1, p0);
            Reg::Mul(vd2, vd1, v2, p0);
            Reg::Mul(vd3, vd1, v1, p0);
            Reg::Sub(vd4, v0, vd3, p0);
            Reg::Add(vd5, vd2, vd4, p0);
            Reg::StoreAlign(dstAddr, vd5, p0);
        }
    }
}

/*!
 * \brief Generate scatter index for 2D pooling (NHWC)
 */
template <typename U, bool SingleRow>
__aicore__ inline void NHWCGenScatterIndex(uint32_t wIn, uint32_t wInDstElms, uint32_t channels,
                                           LocalTensor<U>& indexLocal)
{
    auto dstAddr = (__ubuf__ U*)indexLocal.GetPhyAddr();
    __VEC_SCOPE__
    {
        using regType = typename VciTypeGet<U>::type;
        Reg::RegTensor<U> v0;
        Reg::RegTensor<U> v1;
        Reg::RegTensor<U> v2;
        Reg::RegTensor<U> v3;
        Reg::RegTensor<U> vd0;
        Reg::RegTensor<U> vd1;
        Reg::RegTensor<U> vd2;
        Reg::RegTensor<U> vd3;
        Reg::RegTensor<U> vd4;
        Reg::RegTensor<U> vd5;
        Reg::RegTensor<U> vd6;
        Reg::RegTensor<U> vd7;
        Reg::RegTensor<U> vd8;
        Reg::RegTensor<U> vd9;
        Reg::RegTensor<U> vd10;
        Reg::MaskReg p0 = Reg::CreateMask<U, Reg::MaskPattern::ALL>();
        Reg::Arange((Reg::RegTensor<regType>&)v0, 0);
        if constexpr (SingleRow) {
            Reg::StoreAlign(dstAddr, v0, p0);
        } else {
            Reg::Duplicate(v1, (U)wIn, p0);
            Reg::Duplicate(v2, (U)wInDstElms, p0);
            Reg::Duplicate(v3, (U)channels, p0);
            Reg::Div(vd1, v0, v3, p0);
            Reg::Div(vd2, vd1, v1, p0);
            Reg::Mul(vd3, vd2, v2, p0);
            Reg::Mul(vd4, vd2, v1, p0);
            Reg::Sub(vd5, vd1, vd4, p0);
            Reg::Mul(vd6, vd5, v3, p0);
            Reg::Add(vd7, vd3, vd6, p0);
            Reg::Mul(vd8, vd1, v3, p0);
            Reg::Sub(vd9, v0, vd8, p0);
            Reg::Add(vd10, vd9, vd7, p0);
            Reg::StoreAlign(dstAddr, vd10, p0);
        }
    }
}

/*!
 * \brief Generate gather index for NHWC single-row case
 */
template <typename U>
__aicore__ inline void NHWCGenGatherIndexSingleRow(uint32_t wStride, uint32_t channels, LocalTensor<U>& indexLocal)
{
    auto dstAddr = (__ubuf__ U*)indexLocal.GetPhyAddr();
    __VEC_SCOPE__
    {
        using regType = typename VciTypeGet<U>::type;
        Reg::RegTensor<regType> tmp;
        Reg::RegTensor<U> v0;
        Reg::RegTensor<U> v1;
        Reg::RegTensor<U> v2;
        Reg::RegTensor<U> vd0;
        Reg::RegTensor<U> vd1;
        Reg::RegTensor<U> vd2;
        Reg::RegTensor<U> vd3;
        Reg::RegTensor<U> vd4;
        Reg::RegTensor<U> vd5;
        Reg::MaskReg p0 = Reg::CreateMask<U, Reg::MaskPattern::ALL>();
        Reg::Arange((Reg::RegTensor<regType>&)v0, 0);
        Reg::Duplicate(v1, (U)wStride, p0);
        Reg::Duplicate(v2, (U)channels, p0);
        Reg::Div(vd0, v0, v2, p0);
        Reg::Mul(vd1, vd0, v2, p0);
        Reg::Sub(vd5, v0, vd1, p0);
        Reg::Mul(vd2, vd0, v1, p0);
        Reg::Mul(vd3, vd2, v2, p0);
        Reg::Add(vd4, vd3, vd5, p0);
        Reg::StoreAlign(dstAddr, vd4, p0);
    }
}

/*!
 * \brief Generate gather index for NHWC multi-row case
 */
template <typename U>
__aicore__ inline void NHWCGenGatherIndexMultiRow(uint32_t wFactorOut, uint32_t wInElms, uint32_t hStride,
                                                  uint32_t wStride, uint32_t channels, LocalTensor<U>& indexLocal)
{
    auto dstAddr = (__ubuf__ U*)indexLocal.GetPhyAddr();
    __VEC_SCOPE__
    {
        using regType = typename VciTypeGet<U>::type;
        Reg::RegTensor<U> v0;
        Reg::RegTensor<U> v1;
        Reg::RegTensor<U> v2;
        Reg::RegTensor<U> v3;
        Reg::RegTensor<U> v4;
        Reg::RegTensor<U> v5;
        Reg::RegTensor<U> vd0;
        Reg::RegTensor<U> vd1;
        Reg::RegTensor<U> vd2;
        Reg::RegTensor<U> vd3;
        Reg::RegTensor<U> vd4;
        Reg::RegTensor<U> vd5;
        Reg::RegTensor<U> vd6;
        Reg::RegTensor<U> vd7;
        Reg::RegTensor<U> vd8;
        Reg::RegTensor<U> vd9;
        Reg::RegTensor<U> vd10;
        Reg::RegTensor<U> vd11;
        Reg::RegTensor<U> vd12;
        Reg::RegTensor<U> vd13;
        Reg::MaskReg p0 = Reg::CreateMask<U, Reg::MaskPattern::ALL>();
        Reg::Arange((Reg::RegTensor<regType>&)v0, 0);
        Reg::Duplicate(v1, (U)wFactorOut, p0);
        Reg::Duplicate(v2, (U)wInElms, p0);
        Reg::Duplicate(v3, (U)hStride, p0);
        Reg::Duplicate(v4, (U)wStride, p0);
        Reg::Duplicate(v5, (U)channels, p0);
        Reg::Div(vd1, v0, v5, p0);
        Reg::Div(vd2, vd1, v1, p0);
        Reg::Mul(vd3, vd2, v2, p0);
        Reg::Mul(vd4, vd3, v3, p0);
        Reg::Mul(vd5, vd2, v1, p0);
        Reg::Sub(vd6, vd1, vd5, p0);
        Reg::Mul(vd7, vd6, v4, p0);
        Reg::Mul(vd8, vd7, v5, p0);
        Reg::Add(vd9, vd8, vd4, p0);
        Reg::Mul(vd11, vd1, v5, p0);
        Reg::Sub(vd12, v0, vd11, p0);
        Reg::Add(vd13, vd9, vd12, p0);
        Reg::StoreAlign(dstAddr, vd13, p0);
    }
}

/*!
 * \brief Generate gather index for NHWC multi-batch case
 */
template <typename U>
__aicore__ inline void NHWCGenGatherIndexMultiBatch(uint32_t hFactorOut, uint32_t wFactorOut, uint32_t hIn,
                                                    uint32_t wInElms, uint32_t hStride, uint32_t wStride,
                                                    uint32_t channels, LocalTensor<U>& indexLocal)
{
    auto dstAddr = (__ubuf__ U*)indexLocal.GetPhyAddr();
    U batchElemtsIn = hIn * wInElms;
    U batchElemtsOut = hFactorOut * wFactorOut * channels;
    __VEC_SCOPE__
    {
        using regType = typename VciTypeGet<U>::type;
        Reg::RegTensor<U> v0;
        Reg::RegTensor<U> v1;
        Reg::RegTensor<U> v2;
        Reg::RegTensor<U> v3;
        Reg::RegTensor<U> v4;
        Reg::RegTensor<U> v5;
        Reg::RegTensor<U> v6;
        Reg::RegTensor<U> v7;
        Reg::RegTensor<U> vd0;
        Reg::RegTensor<U> vd1;
        Reg::RegTensor<U> vd2;
        Reg::RegTensor<U> vd4;
        Reg::RegTensor<U> vd5;
        Reg::RegTensor<U> vd6;
        Reg::RegTensor<U> vd8;
        Reg::RegTensor<U> vd12;
        Reg::RegTensor<U> vd14;
        Reg::RegTensor<U> vd17;
        Reg::RegTensor<U> vd18;
        Reg::MaskReg p0 = Reg::CreateMask<U, Reg::MaskPattern::ALL>();
        Reg::Arange((Reg::RegTensor<regType>&)v0, 0);
        Reg::Duplicate(v1, (U)wFactorOut, p0);
        Reg::Duplicate(v2, (U)wInElms, p0);
        Reg::Duplicate(v3, (U)hStride, p0);
        Reg::Duplicate(v4, (U)wStride, p0);
        Reg::Duplicate(v5, (U)channels, p0);
        Reg::Duplicate(v6, (U)batchElemtsIn, p0);
        Reg::Duplicate(v7, (U)batchElemtsOut, p0);
        Reg::Div(vd1, v0, v7, p0);
        Reg::Mul(vd2, vd1, v6, p0);
        Reg::Mul(vd4, vd1, v7, p0);
        Reg::Sub(vd4, v0, vd4, p0);
        Reg::Div(vd5, vd4, v5, p0);
        Reg::Div(vd6, vd5, v1, p0);
        Reg::Mul(vd8, vd6, v2, p0);
        Reg::Mul(vd8, vd8, v3, p0);
        Reg::Mul(vd12, vd6, v1, p0);
        Reg::Sub(vd12, vd5, vd12, p0);
        Reg::Mul(vd12, vd12, v4, p0);
        Reg::Mul(vd12, vd12, v5, p0);
        Reg::Add(vd14, vd12, vd8, p0);
        Reg::Add(vd14, vd14, vd2, p0);
        Reg::Div(vd17, v0, v5, p0);
        Reg::Mul(vd17, vd17, v5, p0);
        Reg::Sub(vd17, v0, vd17, p0);
        Reg::Add(vd18, vd14, vd17, p0);
        Reg::StoreAlign(dstAddr, vd18, p0);
    }
}

/*!
 * \brief Generate gather index for NCHW multi-batch case
 */
template <typename U>
__aicore__ inline void GenGatherIndexMultiBatch(uint32_t hFactorOut, uint32_t wFactorOut, uint32_t batchElemtsIn,
                                                uint32_t wIn, uint32_t hStride, uint32_t wStride,
                                                LocalTensor<U>& indexLocal)
{
    auto dstAddr = (__ubuf__ U*)indexLocal.GetPhyAddr();
    U batchElemtsOut = hFactorOut * wFactorOut;
    __VEC_SCOPE__
    {
        using regType = typename VciTypeGet<U>::type;
        Reg::RegTensor<U> v0;
        Reg::RegTensor<U> v1;
        Reg::RegTensor<U> v2;
        Reg::RegTensor<U> v3;
        Reg::RegTensor<U> v4;
        Reg::RegTensor<U> v5;
        Reg::RegTensor<U> v6;
        Reg::RegTensor<U> vd0;
        Reg::RegTensor<U> vd1;
        Reg::RegTensor<U> vd2;
        Reg::RegTensor<U> vd3;
        Reg::RegTensor<U> vd4;
        Reg::RegTensor<U> vd5;
        Reg::RegTensor<U> vd6;
        Reg::RegTensor<U> vd7;
        Reg::RegTensor<U> vd8;
        Reg::RegTensor<U> vd9;
        Reg::RegTensor<U> vd10;
        Reg::RegTensor<U> vd11;
        Reg::RegTensor<U> vd12;
        Reg::MaskReg p0 = Reg::CreateMask<U, Reg::MaskPattern::ALL>();
        Reg::Arange((Reg::RegTensor<regType>&)v0, 0);
        Reg::Duplicate(v1, (U)wFactorOut, p0);
        Reg::Duplicate(v2, (U)wIn, p0);
        Reg::Duplicate(v3, (U)hStride, p0);
        Reg::Duplicate(v4, (U)wStride, p0);
        Reg::Duplicate(v5, (U)batchElemtsIn, p0);
        Reg::Duplicate(v6, (U)batchElemtsOut, p0);
        Reg::Div(vd1, v0, v6, p0);
        Reg::Mul(vd2, vd1, v5, p0);
        Reg::Mul(vd3, vd1, v6, p0);
        Reg::Sub(vd4, v0, vd3, p0);
        Reg::Div(vd5, vd4, v1, p0);
        Reg::Mul(vd6, vd5, v2, p0);
        Reg::Mul(vd7, vd6, v3, p0);
        Reg::Mul(vd8, vd5, v1, p0);
        Reg::Sub(vd9, vd4, vd8, p0);
        Reg::Mul(vd10, vd9, v4, p0);
        Reg::Add(vd11, vd7, vd10, p0);
        Reg::Add(vd12, vd2, vd11, p0);
        Reg::StoreAlign(dstAddr, vd12, p0);
    }
}

/*!
 * \brief Generate gather index for NCHW multi-row case
 */
template <typename U>
__aicore__ inline void GenGatherIndexMultiRow(uint32_t wFactorOut, uint32_t wIn, uint32_t hStride, uint32_t wStride,
                                              LocalTensor<U>& indexLocal)
{
    auto dstAddr = (__ubuf__ U*)indexLocal.GetPhyAddr();
    __VEC_SCOPE__
    {
        using regType = typename VciTypeGet<U>::type;
        Reg::RegTensor<U> v0;
        Reg::RegTensor<U> v1;
        Reg::RegTensor<U> v2;
        Reg::RegTensor<U> v3;
        Reg::RegTensor<U> v4;
        Reg::RegTensor<U> vd0;
        Reg::RegTensor<U> vd1;
        Reg::RegTensor<U> vd2;
        Reg::RegTensor<U> vd3;
        Reg::RegTensor<U> vd4;
        Reg::RegTensor<U> vd5;
        Reg::RegTensor<U> vd6;
        Reg::RegTensor<U> vd7;
        Reg::MaskReg p0 = Reg::CreateMask<U, Reg::MaskPattern::ALL>();
        Reg::Arange((Reg::RegTensor<regType>&)v0, 0);
        Reg::Duplicate(v1, (U)wFactorOut, p0);
        Reg::Duplicate(v2, (U)wIn, p0);
        Reg::Duplicate(v3, (U)hStride, p0);
        Reg::Duplicate(v4, (U)wStride, p0);
        Reg::Div(vd1, v0, v1, p0);
        Reg::Mul(vd2, vd1, v2, p0);
        Reg::Mul(vd3, vd2, v3, p0);
        Reg::Mul(vd4, vd1, v1, p0);
        Reg::Sub(vd5, v0, vd4, p0);
        Reg::Mul(vd6, vd5, v4, p0);
        Reg::Add(vd7, vd3, vd6, p0);
        Reg::StoreAlign(dstAddr, vd7, p0);
    }
}

/*!
 * \brief Generate gather index for NCHW single-row case
 */
template <typename U>
__aicore__ inline void GenGatherIndexSingleRow(uint32_t wStride, LocalTensor<U>& indexLocal)
{
    auto dstAddr = (__ubuf__ U*)indexLocal.GetPhyAddr();
    __VEC_SCOPE__
    {
        using regType = typename VciTypeGet<U>::type;
        Reg::RegTensor<U> v0;
        Reg::RegTensor<U> v1;
        Reg::RegTensor<U> vd0;
        Reg::MaskReg p0 = Reg::CreateMask<U, Reg::MaskPattern::ALL>();
        Reg::Arange((Reg::RegTensor<regType>&)v0, 0);
        Reg::Duplicate(v1, (U)wStride, p0);
        Reg::Mul(vd0, v0, v1, p0);
        Reg::StoreAlign(dstAddr, vd0, p0);
    }
}

/*!
 * \brief Generate gather index for single-kernel (full kernel window) case
 */
template <typename U>
__aicore__ inline void GenGatherIndexSingleKernel(uint32_t wIn, uint32_t kW, uint32_t kH, LocalTensor<U>& indexLocal)
{
    auto dstAddr = (__ubuf__ U*)indexLocal.GetPhyAddr();
    uint16_t repeatNum = Ops::Base::GetVRegSize() / sizeof(U);
    uint16_t loopNum = (kW * kH + repeatNum - 1) / repeatNum;
    __VEC_SCOPE__
    {
        using regType = typename VciTypeGet<U>::type;
        Reg::RegTensor<U> v0;
        Reg::RegTensor<U> v1;
        Reg::RegTensor<U> v2;
        Reg::RegTensor<U> vd1;
        Reg::RegTensor<U> vd2;
        Reg::RegTensor<U> vd3;
        Reg::RegTensor<U> vd4;
        Reg::RegTensor<U> vd5;
        Reg::MaskReg p0 = Reg::CreateMask<U, Reg::MaskPattern::ALL>();
        for (uint16_t i = 0; i < loopNum; i++) {
            Reg::Arange((Reg::RegTensor<regType>&)v0, i * repeatNum);
            Reg::Duplicate(v1, (U)kW, p0);
            Reg::Duplicate(v2, (U)wIn, p0);
            Reg::Div(vd1, v0, v1, p0);
            Reg::Mul(vd2, vd1, v2, p0);
            Reg::Mul(vd3, vd1, v1, p0);
            Reg::Sub(vd4, v0, vd3, p0);
            Reg::Add(vd5, vd2, vd4, p0);
            Reg::StoreAlign(dstAddr + i * repeatNum, vd5, p0);
        }
    }
}

} // namespace PoolCommon

#endif // POOL_GATHER_SCATTER_2D_H_
