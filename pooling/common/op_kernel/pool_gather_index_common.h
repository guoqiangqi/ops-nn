/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it
 * under the terms of the CANN Open Software License Agreement Version 2.0.
 */

/*!
 * \file pool_gather_index_common.h
 * \brief Common gather/scatter index generation for NCHW and NHWC pooling kernels.
 */

#ifndef POOLING_COMMON_POOL_GATHER_INDEX_COMMON_H_
#define POOLING_COMMON_POOL_GATHER_INDEX_COMMON_H_

#include "kernel_operator.h"
#include "pool_kernel_common.h"

namespace PoolingCommon {
using namespace AscendC;

// ============================================================
// NCHW Gather Index Generation
// ============================================================

template <typename U>
__aicore__ inline void GenGatherIndexSingleRow(uint32_t wStride, LocalTensor<U>& indexLocal)
{
    auto dstAddr = (__ubuf__ U*)indexLocal.GetPhyAddr();
    __VEC_SCOPE__
    {
        using regType = typename VciTypeGet<U>::type;
        AscendC::MicroAPI::RegTensor<U> v0;
        AscendC::MicroAPI::RegTensor<U> v1;
        AscendC::MicroAPI::RegTensor<U> vd0;
        AscendC::MicroAPI::MaskReg p0 = AscendC::MicroAPI::CreateMask<U, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::Arange((AscendC::MicroAPI::RegTensor<regType>&)v0, 0);
        AscendC::MicroAPI::Duplicate(v1, (U)wStride, p0);
        AscendC::MicroAPI::Mul(vd0, v0, v1, p0);
        AscendC::MicroAPI::DataCopy(dstAddr, vd0, p0);
    }
}

template <typename U>
__aicore__ inline void GenGatherIndexMultiRow(uint32_t wFactorOut, uint32_t wIn, uint32_t hStride, uint32_t wStride,
                                              LocalTensor<U>& indexLocal)
{
    auto dstAddr = (__ubuf__ U*)indexLocal.GetPhyAddr();
    __VEC_SCOPE__
    {
        using regType = typename VciTypeGet<U>::type;
        AscendC::MicroAPI::RegTensor<U> v0;
        AscendC::MicroAPI::RegTensor<U> v1;
        AscendC::MicroAPI::RegTensor<U> v2;
        AscendC::MicroAPI::RegTensor<U> v3;
        AscendC::MicroAPI::RegTensor<U> v4;
        AscendC::MicroAPI::RegTensor<U> vd0;
        AscendC::MicroAPI::RegTensor<U> vd1;
        AscendC::MicroAPI::RegTensor<U> vd2;
        AscendC::MicroAPI::RegTensor<U> vd3;
        AscendC::MicroAPI::RegTensor<U> vd4;
        AscendC::MicroAPI::RegTensor<U> vd5;
        AscendC::MicroAPI::RegTensor<U> vd6;
        AscendC::MicroAPI::RegTensor<U> vd7;
        AscendC::MicroAPI::MaskReg p0 = AscendC::MicroAPI::CreateMask<U, AscendC::MicroAPI::MaskPattern::ALL>();

        AscendC::MicroAPI::Arange((AscendC::MicroAPI::RegTensor<regType>&)v0, 0);
        AscendC::MicroAPI::Duplicate(v1, (U)wFactorOut, p0);
        AscendC::MicroAPI::Duplicate(v2, (U)wIn, p0);
        AscendC::MicroAPI::Duplicate(v3, (U)hStride, p0);
        AscendC::MicroAPI::Duplicate(v4, (U)wStride, p0);

        AscendC::MicroAPI::Div(vd1, v0, v1, p0);   // i / wFactorOut
        AscendC::MicroAPI::Mul(vd2, vd1, v2, p0);  // (i / wFactorOut * wIn)
        AscendC::MicroAPI::Mul(vd3, vd2, v3, p0);  // (i / wFactorOut * wIn * hStride)
        AscendC::MicroAPI::Mul(vd4, vd1, v1, p0);  // (i / wFactorOut * wFactorOut)
        AscendC::MicroAPI::Sub(vd5, v0, vd4, p0);  // i % wFactor
        AscendC::MicroAPI::Mul(vd6, vd5, v4, p0);  // i % wFactorOut * wStride
        AscendC::MicroAPI::Add(vd7, vd3, vd6, p0); // (i / wFactorOut * wIn * hStride + i % wFactorOut * wStride)
        AscendC::MicroAPI::DataCopy(dstAddr, vd7, p0);
    }
}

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
        AscendC::MicroAPI::RegTensor<U> v0;
        AscendC::MicroAPI::RegTensor<U> v1;
        AscendC::MicroAPI::RegTensor<U> v2;
        AscendC::MicroAPI::RegTensor<U> v3;
        AscendC::MicroAPI::RegTensor<U> v4;
        AscendC::MicroAPI::RegTensor<U> v5;
        AscendC::MicroAPI::RegTensor<U> v6;
        AscendC::MicroAPI::RegTensor<U> vd0;
        AscendC::MicroAPI::RegTensor<U> vd1;
        AscendC::MicroAPI::RegTensor<U> vd2;
        AscendC::MicroAPI::RegTensor<U> vd3;
        AscendC::MicroAPI::RegTensor<U> vd4;
        AscendC::MicroAPI::RegTensor<U> vd5;
        AscendC::MicroAPI::RegTensor<U> vd6;
        AscendC::MicroAPI::RegTensor<U> vd7;
        AscendC::MicroAPI::RegTensor<U> vd8;
        AscendC::MicroAPI::RegTensor<U> vd9;
        AscendC::MicroAPI::RegTensor<U> vd10;
        AscendC::MicroAPI::RegTensor<U> vd11;
        AscendC::MicroAPI::RegTensor<U> vd12;
        AscendC::MicroAPI::MaskReg p0 = AscendC::MicroAPI::CreateMask<U, AscendC::MicroAPI::MaskPattern::ALL>();

        AscendC::MicroAPI::Arange((AscendC::MicroAPI::RegTensor<regType>&)v0, 0);
        AscendC::MicroAPI::Duplicate(v1, (U)wFactorOut, p0);
        AscendC::MicroAPI::Duplicate(v2, (U)wIn, p0);
        AscendC::MicroAPI::Duplicate(v3, (U)hStride, p0);
        AscendC::MicroAPI::Duplicate(v4, (U)wStride, p0);
        AscendC::MicroAPI::Duplicate(v5, (U)batchElemtsIn, p0);
        AscendC::MicroAPI::Duplicate(v6, (U)batchElemtsOut, p0);

        AscendC::MicroAPI::Div(vd1, v0, v6, p0);  // i / (rows * cols)
        AscendC::MicroAPI::Mul(vd2, vd1, v5, p0); // i / (rows * cols) * batchElemtsIn
        AscendC::MicroAPI::Mul(vd3, vd1, v6, p0); // (i / wFactorOut * wIn * hStride)
        AscendC::MicroAPI::Sub(vd4, v0, vd3, p0); // i % (rows * cols)

        AscendC::MicroAPI::Div(vd5, vd4, v1, p0);    // hwoffset / cols
        AscendC::MicroAPI::Mul(vd6, vd5, v2, p0);    // hwoffset / cols * wIn
        AscendC::MicroAPI::Mul(vd7, vd6, v3, p0);    // hwoffset / cols * wIn * hStride
        AscendC::MicroAPI::Mul(vd8, vd5, v1, p0);    // hwoffset / cols * cols
        AscendC::MicroAPI::Sub(vd9, vd4, vd8, p0);   // hwoffset % cols
        AscendC::MicroAPI::Mul(vd10, vd9, v4, p0);   // hwoffset % cols * wStride
        AscendC::MicroAPI::Add(vd11, vd7, vd10, p0); // hwoffset / cols * wIn * hStride + hwoffset % cols * wStride
        AscendC::MicroAPI::Add(vd12, vd2, vd11, p0);
        AscendC::MicroAPI::DataCopy(dstAddr, vd12, p0);
    }
}

template <typename U>
__aicore__ inline void GenGatherIndexSingleKernel(uint32_t wIn, uint32_t kW, uint32_t kH, LocalTensor<U>& indexLocal)
{
    auto dstAddr = (__ubuf__ U*)indexLocal.GetPhyAddr();
    uint16_t repeatNum = Ops::Base::GetVRegSize() / sizeof(U);
    uint16_t loopNum = (kW * kH + repeatNum - 1) / repeatNum;
    __VEC_SCOPE__
    {
        using regType = typename VciTypeGet<U>::type;
        AscendC::MicroAPI::RegTensor<U> v0;
        AscendC::MicroAPI::RegTensor<U> v1;
        AscendC::MicroAPI::RegTensor<U> v2;
        AscendC::MicroAPI::RegTensor<U> vd1;
        AscendC::MicroAPI::RegTensor<U> vd2;
        AscendC::MicroAPI::RegTensor<U> vd3;
        AscendC::MicroAPI::RegTensor<U> vd4;
        AscendC::MicroAPI::RegTensor<U> vd5;
        AscendC::MicroAPI::MaskReg p0 = AscendC::MicroAPI::CreateMask<U, AscendC::MicroAPI::MaskPattern::ALL>();
        for (uint16_t i = 0; i < loopNum; i++) {
            AscendC::MicroAPI::Arange((AscendC::MicroAPI::RegTensor<regType>&)v0, i * repeatNum);
            AscendC::MicroAPI::Duplicate(v1, (U)kW, p0);
            AscendC::MicroAPI::Duplicate(v2, (U)wIn, p0);

            AscendC::MicroAPI::Div(vd1, v0, v1, p0);
            AscendC::MicroAPI::Mul(vd2, vd1, v2, p0);
            AscendC::MicroAPI::Mul(vd3, vd1, v1, p0);
            AscendC::MicroAPI::Sub(vd4, v0, vd3, p0);
            AscendC::MicroAPI::Add(vd5, vd2, vd4, p0);
            AscendC::MicroAPI::DataCopy(dstAddr + i * repeatNum, vd5, p0);
        }
    }
}

// ============================================================
// NCHW Scatter Index Generation
// ============================================================

template <typename U, bool SingleRow>
__aicore__ inline void GenScatterIndex(uint32_t wIn, uint32_t wInDst, LocalTensor<U>& indexLocal)
{
    auto dstAddr = (__ubuf__ U*)indexLocal.GetPhyAddr();
    __VEC_SCOPE__
    {
        using regType = typename VciTypeGet<U>::type;
        AscendC::MicroAPI::RegTensor<U> v0;
        AscendC::MicroAPI::RegTensor<U> v1;
        AscendC::MicroAPI::RegTensor<U> v2;
        AscendC::MicroAPI::RegTensor<U> vd0;
        AscendC::MicroAPI::RegTensor<U> vd1;
        AscendC::MicroAPI::RegTensor<U> vd2;
        AscendC::MicroAPI::RegTensor<U> vd3;
        AscendC::MicroAPI::RegTensor<U> vd4;
        AscendC::MicroAPI::RegTensor<U> vd5;

        AscendC::MicroAPI::MaskReg p0 = AscendC::MicroAPI::CreateMask<U, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::Arange((AscendC::MicroAPI::RegTensor<regType>&)v0, 0);
        if constexpr (SingleRow) {
            AscendC::MicroAPI::DataCopy(dstAddr, v0, p0);
        } else {
            AscendC::MicroAPI::Duplicate(v1, (U)wIn, p0);
            AscendC::MicroAPI::Duplicate(v2, (U)wInDst, p0);

            AscendC::MicroAPI::Div(vd1, v0, v1, p0);
            AscendC::MicroAPI::Mul(vd2, vd1, v2, p0);
            AscendC::MicroAPI::Mul(vd3, vd1, v1, p0);
            AscendC::MicroAPI::Sub(vd4, v0, vd3, p0);
            AscendC::MicroAPI::Add(vd5, vd2, vd4, p0);
            AscendC::MicroAPI::DataCopy(dstAddr, vd5, p0);
        }
    }
}

// ============================================================
// NHWC Gather Index Generation
// ============================================================

template <typename U>
__aicore__ inline void NHWCGenGatherIndexSingleRow(uint32_t wStride, uint32_t channels, LocalTensor<U>& indexLocal)
{
    auto dstAddr = (__ubuf__ U*)indexLocal.GetPhyAddr();
    __VEC_SCOPE__
    {
        using regType = typename VciTypeGet<U>::type;
        AscendC::MicroAPI::RegTensor<regType> tmp;
        AscendC::MicroAPI::RegTensor<U> v0;
        AscendC::MicroAPI::RegTensor<U> v1;
        AscendC::MicroAPI::RegTensor<U> v2;
        AscendC::MicroAPI::RegTensor<U> vd0;
        AscendC::MicroAPI::RegTensor<U> vd1;
        AscendC::MicroAPI::RegTensor<U> vd2;
        AscendC::MicroAPI::RegTensor<U> vd3;
        AscendC::MicroAPI::RegTensor<U> vd4;
        AscendC::MicroAPI::RegTensor<U> vd5;

        AscendC::MicroAPI::MaskReg p0 = AscendC::MicroAPI::CreateMask<U, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::Arange((AscendC::MicroAPI::RegTensor<regType>&)v0, 0);
        AscendC::MicroAPI::Duplicate(v1, (U)wStride, p0);
        AscendC::MicroAPI::Duplicate(v2, (U)channels, p0);
        AscendC::MicroAPI::Div(vd0, v0, v2, p0); // i / channels
        AscendC::MicroAPI::Mul(vd1, vd0, v2, p0);
        AscendC::MicroAPI::Sub(vd5, v0, vd1, p0);  // i % channel
        AscendC::MicroAPI::Mul(vd2, vd0, v1, p0);  // (i / channel * wstride)
        AscendC::MicroAPI::Mul(vd3, vd2, v2, p0);  // (i / channel * wstride * channels)
        AscendC::MicroAPI::Add(vd4, vd3, vd5, p0); // (i / channel * wstride * channels) + i % channel
        AscendC::MicroAPI::DataCopy(dstAddr, vd4, p0);
    }
}

template <typename U>
__aicore__ inline void NHWCGenGatherIndexMultiRow(uint32_t wFactorOut, uint32_t wInElms, uint32_t hStride,
                                                  uint32_t wStride, uint32_t channels, LocalTensor<U>& indexLocal)
{
    auto dstAddr = (__ubuf__ U*)indexLocal.GetPhyAddr();
    __VEC_SCOPE__
    {
        using regType = typename VciTypeGet<U>::type;
        AscendC::MicroAPI::RegTensor<U> v0;
        AscendC::MicroAPI::RegTensor<U> v1;
        AscendC::MicroAPI::RegTensor<U> v2;
        AscendC::MicroAPI::RegTensor<U> v3;
        AscendC::MicroAPI::RegTensor<U> v4;
        AscendC::MicroAPI::RegTensor<U> v5;
        AscendC::MicroAPI::RegTensor<U> vd0;
        AscendC::MicroAPI::RegTensor<U> vd1;
        AscendC::MicroAPI::RegTensor<U> vd2;
        AscendC::MicroAPI::RegTensor<U> vd3;
        AscendC::MicroAPI::RegTensor<U> vd4;
        AscendC::MicroAPI::RegTensor<U> vd5;
        AscendC::MicroAPI::RegTensor<U> vd6;
        AscendC::MicroAPI::RegTensor<U> vd7;
        AscendC::MicroAPI::RegTensor<U> vd8;
        AscendC::MicroAPI::RegTensor<U> vd9;
        AscendC::MicroAPI::RegTensor<U> vd10;
        AscendC::MicroAPI::RegTensor<U> vd11;
        AscendC::MicroAPI::RegTensor<U> vd12;
        AscendC::MicroAPI::RegTensor<U> vd13;
        AscendC::MicroAPI::MaskReg p0 = AscendC::MicroAPI::CreateMask<U, AscendC::MicroAPI::MaskPattern::ALL>();

        AscendC::MicroAPI::Arange((AscendC::MicroAPI::RegTensor<regType>&)v0, 0);
        AscendC::MicroAPI::Duplicate(v1, (U)wFactorOut, p0);
        AscendC::MicroAPI::Duplicate(v2, (U)wInElms, p0);
        AscendC::MicroAPI::Duplicate(v3, (U)hStride, p0);
        AscendC::MicroAPI::Duplicate(v4, (U)wStride, p0);
        AscendC::MicroAPI::Duplicate(v5, (U)channels, p0);

        AscendC::MicroAPI::Div(vd1, v0, v5, p0);  // i / channels
        AscendC::MicroAPI::Div(vd2, vd1, v1, p0); // i / channels / wFactorOut
        AscendC::MicroAPI::Mul(vd3, vd2, v2, p0); // (i  / channels / wFactorOut * wIn)
        AscendC::MicroAPI::Mul(vd4, vd3, v3, p0); // (i / channels / wFactorOut * wIn * hStride)

        AscendC::MicroAPI::Mul(vd5, vd2, v1, p0);  // (i / channels / wFactorOut * wFactorOut)
        AscendC::MicroAPI::Sub(vd6, vd1, vd5, p0); // (i  / channels) % wFactor
        AscendC::MicroAPI::Mul(vd7, vd6, v4, p0);  // (i  / channels) % wFactorOut * wStride
        AscendC::MicroAPI::Mul(vd8, vd7, v5, p0);  // (i  / channels) % wFactorOut * wStride) * channels

        AscendC::MicroAPI::Add(
            vd9, vd8, vd4,
            p0); // (i  / channels) / wFactorOut * wIn * hStride + (i  / channels) % wFactorOut * wStride * channels)
        AscendC::MicroAPI::Mul(vd11, vd1, v5, p0);  // i / channels * channels
        AscendC::MicroAPI::Sub(vd12, v0, vd11, p0); // i mod channel
        AscendC::MicroAPI::Add(vd13, vd9, vd12, p0);
        AscendC::MicroAPI::DataCopy(dstAddr, vd13, p0);
    }
}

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
        AscendC::MicroAPI::RegTensor<U> v0;
        AscendC::MicroAPI::RegTensor<U> v1;
        AscendC::MicroAPI::RegTensor<U> v2;
        AscendC::MicroAPI::RegTensor<U> v3;
        AscendC::MicroAPI::RegTensor<U> v4;
        AscendC::MicroAPI::RegTensor<U> v5;
        AscendC::MicroAPI::RegTensor<U> v6;
        AscendC::MicroAPI::RegTensor<U> v7;
        AscendC::MicroAPI::RegTensor<U> vd0;
        AscendC::MicroAPI::RegTensor<U> vd1;
        AscendC::MicroAPI::RegTensor<U> vd2;
        AscendC::MicroAPI::RegTensor<U> vd4;
        AscendC::MicroAPI::RegTensor<U> vd5;
        AscendC::MicroAPI::RegTensor<U> vd6;
        AscendC::MicroAPI::RegTensor<U> vd8;
        AscendC::MicroAPI::RegTensor<U> vd12;
        AscendC::MicroAPI::RegTensor<U> vd14;
        AscendC::MicroAPI::RegTensor<U> vd17;
        AscendC::MicroAPI::RegTensor<U> vd18;
        AscendC::MicroAPI::MaskReg p0 = AscendC::MicroAPI::CreateMask<U, AscendC::MicroAPI::MaskPattern::ALL>();

        AscendC::MicroAPI::Arange((AscendC::MicroAPI::RegTensor<regType>&)v0, 0);
        AscendC::MicroAPI::Duplicate(v1, (U)wFactorOut, p0);
        AscendC::MicroAPI::Duplicate(v2, (U)wInElms, p0);
        AscendC::MicroAPI::Duplicate(v3, (U)hStride, p0);
        AscendC::MicroAPI::Duplicate(v4, (U)wStride, p0);
        AscendC::MicroAPI::Duplicate(v5, (U)channels, p0);
        AscendC::MicroAPI::Duplicate(v6, (U)batchElemtsIn, p0);
        AscendC::MicroAPI::Duplicate(v7, (U)batchElemtsOut, p0);

        AscendC::MicroAPI::Div(vd1, v0, v7, p0);  // i / (rows * cols * channels)
        AscendC::MicroAPI::Mul(vd2, vd1, v6, p0); // i / (rows * cols * channels) * batchElemtsIn

        AscendC::MicroAPI::Mul(vd4, vd1, v7, p0); // (i / (rows * cols * channels) * (rows * cols * channels)
        AscendC::MicroAPI::Sub(vd4, v0, vd4, p0); // i % (rows * cols * channels)

        AscendC::MicroAPI::Div(vd5, vd4, v5, p0); // hwoffset / channels
        AscendC::MicroAPI::Div(vd6, vd5, v1, p0); // hwoffset / channels / wfout
        AscendC::MicroAPI::Mul(vd8, vd6, v2, p0); // hwoffset / channels / wfout * win
        AscendC::MicroAPI::Mul(vd8, vd8, v3, p0); // hwoffset / channels / wfout * hstride

        AscendC::MicroAPI::Mul(vd12, vd6, v1, p0);   // hwoffset / channels / wfout * wfout
        AscendC::MicroAPI::Sub(vd12, vd5, vd12, p0); // hwoffset / channels % wfout
        AscendC::MicroAPI::Mul(vd12, vd12, v4, p0);  // hwoffset / channels % wfout * wstride
        AscendC::MicroAPI::Mul(vd12, vd12, v5, p0);  // (hwoffset / channels % wfout * wstride) * channels

        AscendC::MicroAPI::Add(vd14, vd12, vd8, p0);
        AscendC::MicroAPI::Add(vd14, vd14, vd2, p0);

        AscendC::MicroAPI::Div(vd17, v0, v5, p0);   // i / channels
        AscendC::MicroAPI::Mul(vd17, vd17, v5, p0); // i / channels * channels
        AscendC::MicroAPI::Sub(vd17, v0, vd17, p0); // i % channels

        AscendC::MicroAPI::Add(vd18, vd14, vd17, p0);
        AscendC::MicroAPI::DataCopy(dstAddr, vd18, p0);
    }
}

// ============================================================
// NHWC Scatter Index Generation
// ============================================================

template <typename U, bool SingleRow>
__aicore__ inline void NHWCGenScatterIndex(uint32_t wIn, uint32_t wInDstElms, uint32_t channels,
                                           LocalTensor<U>& indexLocal)
{
    auto dstAddr = (__ubuf__ U*)indexLocal.GetPhyAddr();
    __VEC_SCOPE__
    {
        using regType = typename VciTypeGet<U>::type;
        AscendC::MicroAPI::RegTensor<U> v0;
        AscendC::MicroAPI::RegTensor<U> v1;
        AscendC::MicroAPI::RegTensor<U> v2;
        AscendC::MicroAPI::RegTensor<U> v3;
        AscendC::MicroAPI::RegTensor<U> vd0;
        AscendC::MicroAPI::RegTensor<U> vd1;
        AscendC::MicroAPI::RegTensor<U> vd2;
        AscendC::MicroAPI::RegTensor<U> vd3;
        AscendC::MicroAPI::RegTensor<U> vd4;
        AscendC::MicroAPI::RegTensor<U> vd5;
        AscendC::MicroAPI::RegTensor<U> vd6;
        AscendC::MicroAPI::RegTensor<U> vd7;
        AscendC::MicroAPI::RegTensor<U> vd8;
        AscendC::MicroAPI::RegTensor<U> vd9;
        AscendC::MicroAPI::RegTensor<U> vd10;

        AscendC::MicroAPI::MaskReg p0 = AscendC::MicroAPI::CreateMask<U, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::Arange((AscendC::MicroAPI::RegTensor<regType>&)v0, 0);
        if constexpr (SingleRow) {
            AscendC::MicroAPI::DataCopy(dstAddr, v0, p0);
        } else {
            AscendC::MicroAPI::Duplicate(v1, (U)wIn, p0);
            AscendC::MicroAPI::Duplicate(v2, (U)wInDstElms, p0);
            AscendC::MicroAPI::Duplicate(v3, (U)channels, p0);

            AscendC::MicroAPI::Div(vd1, v0, v3, p0);  // i / channels
            AscendC::MicroAPI::Div(vd2, vd1, v1, p0); // i / channels / win
            AscendC::MicroAPI::Mul(vd3, vd2, v2, p0); // i / channels / win * winDst

            AscendC::MicroAPI::Mul(vd4, vd2, v1, p0);  // i / channels / win * win
            AscendC::MicroAPI::Sub(vd5, vd1, vd4, p0); // i / channels mod win
            AscendC::MicroAPI::Mul(vd6, vd5, v3, p0);  // (i / channels mod win) * channels
            AscendC::MicroAPI::Add(vd7, vd3, vd6, p0); // i / channels / win * winDst + i / channels mod win * channels

            AscendC::MicroAPI::Mul(vd8, vd1, v3, p0);
            AscendC::MicroAPI::Sub(vd9, v0, vd8, p0); // i mod channels

            AscendC::MicroAPI::Add(vd10, vd9, vd7, p0);
            AscendC::MicroAPI::DataCopy(dstAddr, vd10, p0);
        }
    }
}

// ============================================================
// CalGatterIndex 2D/3D/4D for gather index calculation
// ============================================================

template <typename T>
__aicore__ inline void CalGatherIndex2D(MicroAPI::RegTensor<T>& indexReg, T rate2D, T num1D, T rate1D = 1)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::RegTensor<T> segScalarReg;
    AscendC::MicroAPI::RegTensor<T> tmpReg;
    AscendC::MicroAPI::RegTensor<T> constReg;
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::Duplicate(constReg, T(num1D));
    AscendC::MicroAPI::Div(segScalarReg, indexReg, constReg, preg);
    AscendC::MicroAPI::Muls(tmpReg, segScalarReg, T(num1D), preg);
    AscendC::MicroAPI::Sub(indexReg, indexReg, tmpReg, preg);
    AscendC::MicroAPI::Muls(indexReg, indexReg, T(rate1D), preg);
    AscendC::MicroAPI::Muls(segScalarReg, segScalarReg, T(rate2D), preg);
    AscendC::MicroAPI::Add(indexReg, indexReg, segScalarReg, preg);
}

template <typename T>
__aicore__ inline void CalGatherIndex3D(MicroAPI::RegTensor<T>& indexReg, T rate3D, T num2D, T rate2D, T num1D,
                                        T rate1D = 1)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::RegTensor<T> segScalarReg;
    AscendC::MicroAPI::RegTensor<T> segScalarReg2;
    AscendC::MicroAPI::RegTensor<T> tmpReg;
    AscendC::MicroAPI::RegTensor<T> constReg;
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::Duplicate(constReg, T(num2D));
    AscendC::MicroAPI::Div(segScalarReg2, indexReg, constReg, preg);
    AscendC::MicroAPI::Muls(tmpReg, segScalarReg2, T(num2D), preg);
    AscendC::MicroAPI::Sub(indexReg, indexReg, tmpReg, preg);
    AscendC::MicroAPI::Muls(segScalarReg2, segScalarReg2, T(rate3D), preg);
    AscendC::MicroAPI::Duplicate(constReg, T(num1D));
    AscendC::MicroAPI::Div(segScalarReg, indexReg, constReg, preg);
    AscendC::MicroAPI::Muls(tmpReg, segScalarReg, T(num1D), preg);
    AscendC::MicroAPI::Sub(indexReg, indexReg, tmpReg, preg);
    AscendC::MicroAPI::Muls(indexReg, indexReg, T(rate1D), preg);
    AscendC::MicroAPI::Muls(segScalarReg, segScalarReg, T(rate2D), preg);
    AscendC::MicroAPI::Add(indexReg, indexReg, segScalarReg, preg);
    AscendC::MicroAPI::Add(indexReg, indexReg, segScalarReg2, preg);
}

template <typename T>
__aicore__ inline void CalGatherIndex4D(MicroAPI::RegTensor<T>& indexReg, T rate4D, T num3D, T rate3D, T num2D,
                                        T rate2D, T num1D, T rate1D = 1)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::RegTensor<T> segScalarReg;
    AscendC::MicroAPI::RegTensor<T> segScalarReg2;
    AscendC::MicroAPI::RegTensor<T> segScalarReg3;
    AscendC::MicroAPI::RegTensor<T> tmpReg;
    AscendC::MicroAPI::RegTensor<T> constReg;
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::Duplicate(constReg, T(num3D));
    AscendC::MicroAPI::Div(segScalarReg3, indexReg, constReg, preg);
    AscendC::MicroAPI::Muls(tmpReg, segScalarReg3, T(num3D), preg);
    AscendC::MicroAPI::Sub(indexReg, indexReg, tmpReg, preg);
    AscendC::MicroAPI::Muls(segScalarReg3, segScalarReg3, T(rate4D), preg);
    AscendC::MicroAPI::Duplicate(constReg, T(num2D));
    AscendC::MicroAPI::Div(segScalarReg2, indexReg, constReg, preg);
    AscendC::MicroAPI::Muls(tmpReg, segScalarReg2, T(num2D), preg);
    AscendC::MicroAPI::Sub(indexReg, indexReg, tmpReg, preg);
    AscendC::MicroAPI::Muls(segScalarReg2, segScalarReg2, T(rate3D), preg);
    AscendC::MicroAPI::Duplicate(constReg, T(num1D));
    AscendC::MicroAPI::Div(segScalarReg, indexReg, constReg, preg);
    AscendC::MicroAPI::Muls(tmpReg, segScalarReg, T(num1D), preg);
    AscendC::MicroAPI::Sub(indexReg, indexReg, tmpReg, preg);
    AscendC::MicroAPI::Muls(indexReg, indexReg, T(rate1D), preg);
    AscendC::MicroAPI::Muls(segScalarReg, segScalarReg, T(rate2D), preg);
    AscendC::MicroAPI::Add(indexReg, indexReg, segScalarReg, preg);
    AscendC::MicroAPI::Add(indexReg, indexReg, segScalarReg2, preg);
    AscendC::MicroAPI::Add(indexReg, indexReg, segScalarReg3, preg);
}

} // namespace PoolingCommon
#endif // POOLING_COMMON_POOL_GATHER_INDEX_COMMON_H_
