/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR
 * A PARTICULAR PURPOSE. See LICENSE in the root of the software repository for
 * the full text of the License.
 */

/*!
 * \file confusion_softmax_grad_vf.h
 * \brief Register-level vector functions (__simd_vf__) for ConfusionSoftmaxGrad
 * on Ascend 950.
 *
 * These __simd_vf__ functions operate on UB addresses and scalar arguments.
 * GM transfers, queue management, and dispatch are handled by the caller.
 *
 * Note: VF 体内禁止调用 __aicore__ 标记的宿主函数（如
 * CeilDivision/ops::CeilDiv）， 块内此类循环次数计算已展开为等价算术 (num + VL
 * - 1) / VL（分母为非零常量，与 CeilDivision 的 (num1 + num2 - 1) / num2
 * 分支完全等价）。
 */

#ifndef ASCENDC_CONFUSION_SOFTMAX_GRAD_VF_H_
#define ASCENDC_CONFUSION_SOFTMAX_GRAD_VF_H_

#include "kernel_operator.h"
#include "../confusion_softmax_grad_base.h"
namespace ConfusionSoftmaxGradOps {
using AscendC::Reg::LoadAlign;
using AscendC::Reg::Reduce;
using AscendC::Reg::StoreAlign;
using namespace AscendC;
using AscendC::Reg::Add;
using AscendC::Reg::AscendC;
using AscendC::Reg::Cast;
using AscendC::Reg::CreateAddrReg;
using AscendC::Reg::CreateMask;
using AscendC::Reg::Duplicate;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::Move;
using AscendC::Reg::Mul;
using AscendC::Reg::Reduce;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::StoreUnAlign;
using AscendC::Reg::StoreUnAlignPost;
using AscendC::Reg::Sub;
using AscendC::Reg::UnalignRegForStore;
using AscendC::Reg::UpdateMask;
// __simd_callee__ helpers：dtype 自适应 Load/Store，仅被本文件 VF 体内调用。

template <typename T>
__simd_callee__ inline void LoadTensorForDtypeTCallee(__ubuf__ T* src, AscendC::Reg::RegTensor<float>& dst,
                                                      AscendC::Reg::MaskReg& preg, AddrReg& addr)
{
    if constexpr (IsSameType<T, float>::value) {
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(dst, src, addr);
    } else {
        AscendC::Reg::RegTensor<T> xFp16;
        LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(xFp16, src, addr);
        Cast<float, T, castTraitFp16ToFp32>(dst, xFp16, preg);
    }
}

template <typename T>
__simd_callee__ inline void StoreTensorForDtypeTCallee(__ubuf__ T* dst, AscendC::Reg::RegTensor<float>& src,
                                                       AscendC::Reg::MaskReg& preg, AddrReg& addr)
{
    if constexpr (IsSameType<T, float>::value) {
        StoreAlign<T, AscendC::Reg::StoreDist::DIST_NORM>(dst, src, addr, preg);
    } else {
        AscendC::Reg::RegTensor<T> xFp16;
        Cast<T, float, castTraitFp32ToFp16>(xFp16, src, preg);
        StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst, xFp16, addr, preg);
    }
}

// ArRecompute：cast + mul 主块 / fold 累加块 / 输出块

template <typename T>
__simd_vf__ inline void ArRecomputeMainBlockComputeVF(__ubuf__ float* dst, __ubuf__ T* x0Local, __ubuf__ T* x1Local,
                                                      uint32_t ubFactor)
{
    AscendC::Reg::RegTensor<float> reg0, reg1;
    AscendC::Reg::MaskReg pregMask;

    uint32_t sreg = ubFactor;
    uint16_t loopNum = (ubFactor + VL_FP32 - 1) / VL_FP32;
    for (uint16_t j = 0; j < loopNum; j++) {
        pregMask = AscendC::Reg::UpdateMask<float>(sreg);
        AscendC::Reg::AddrReg dataOff = AscendC::Reg::CreateAddrReg<T>(j, VL_FP32);
        LoadTensorForDtypeTCallee<T>(x0Local, reg0, pregMask, dataOff);
        LoadTensorForDtypeTCallee<T>(x1Local, reg1, pregMask, dataOff);

        Mul(reg0, reg0, reg1, pregMask);

        AscendC::Reg::AddrReg dstOff = AscendC::Reg::CreateAddrReg<float>(j, VL_FP32);
        AscendC::Reg::StoreAlign(dst, reg0, dstOff, pregMask);
    }
}

template <typename T>
__simd_vf__ inline void ArRecomputeFoldBlockComputeVF(__ubuf__ float* dst, __ubuf__ T* x0Local, __ubuf__ T* x1Local,
                                                      uint32_t ubFactor)
{
    AscendC::Reg::RegTensor<float> reg0, reg1;
    AscendC::Reg::MaskReg pregMask;
    AscendC::Reg::MaskReg maskFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();

    uint16_t loopTimes = (ubFactor + VL_FP32 - 1) / VL_FP32;
    uint32_t sreg = ubFactor;
    for (uint16_t j = 0; j < loopTimes; j++) {
        pregMask = AscendC::Reg::UpdateMask<float>(sreg);
        AscendC::Reg::AddrReg dataOff = AscendC::Reg::CreateAddrReg<T>(j, VL_FP32);
        LoadTensorForDtypeTCallee<T>(x0Local, reg0, pregMask, dataOff);
        LoadTensorForDtypeTCallee<T>(x1Local, reg1, pregMask, dataOff);

        Mul(reg1, reg0, reg1, pregMask);

        AscendC::Reg::AddrReg dstOff = AscendC::Reg::CreateAddrReg<float>(j, VL_FP32);
        AscendC::Reg::LoadAlign(reg0, dst, dstOff);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        Add<float, AscendC::Reg::MaskMergeMode::MERGING>(reg0, reg0, reg1, pregMask);
#else
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(reg1, reg0, reg1, pregMask);
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(reg0, reg1, pregMask);
#endif

        AscendC::Reg::StoreAlign(dst, reg0, dstOff, maskFull);
    }
}

template <typename T>
__simd_vf__ inline void ArRecomputeCalcOutComputeVF(__ubuf__ float* xSumLocal, __ubuf__ T* x0Local, __ubuf__ T* yLocal,
                                                    uint32_t ubFactor)
{
    AscendC::Reg::RegTensor<float> sumReg, x0Reg;
    AscendC::Reg::MaskReg pregMask;

    uint32_t sreg = ubFactor;
    uint16_t loopTimes = (ubFactor + VL_FP32 - 1) / VL_FP32;

    AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(sumReg, xSumLocal);

    for (uint16_t j = 0; j < loopTimes; j++) {
        pregMask = AscendC::Reg::UpdateMask<float>(sreg);
        AscendC::Reg::AddrReg dataOff = AscendC::Reg::CreateAddrReg<T>(j, VL_FP32);
        LoadTensorForDtypeTCallee<T>(x0Local, x0Reg, pregMask, dataOff);
        Sub(x0Reg, x0Reg, sumReg, pregMask);
        StoreTensorForDtypeTCallee<T>(yLocal, x0Reg, pregMask, dataOff);
    }
}

// AR FullLoad：NormComputePostWithMul / NormCompute / NormComputePost

template <typename T>
__simd_vf__ inline void ArFullLoadPostWithMulSmallVF(__ubuf__ T* dst, __ubuf__ T* x0, __ubuf__ T* x1,
                                                     uint16_t loopTimes, int64_t stride, int64_t rSize)
{
    uint32_t count = static_cast<uint32_t>(rSize);
    AscendC::Reg::RegTensor<float> reg0, reg1, reg2;
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg maskOri;
    for (uint16_t i = 0; i < loopTimes; ++i) {
        AscendC::Reg::AddrReg dataOff = AscendC::Reg::CreateAddrReg<T>(i, stride);
        LoadTensorForDtypeTCallee<T>(x0, reg0, pMask, dataOff);
        LoadTensorForDtypeTCallee<T>(x1, reg1, pMask, dataOff);
        AscendC::Reg::Mul(reg2, reg0, reg1, pMask);
        Reduce<AscendC::Reg::ReduceType::SUM>(reg2, reg2, pMask);
        Duplicate(reg2, reg2, pFull);
        AscendC::Reg::Sub(reg0, reg0, reg2, pMask);
        StoreTensorForDtypeTCallee<T>(dst, reg0, pMask, dataOff);
    }
}

template <typename T>
__simd_vf__ inline void ArFullLoadPostWithMulLargeVF(__ubuf__ T* dst, __ubuf__ T* x0, __ubuf__ T* x0_1, __ubuf__ T* x1,
                                                     __ubuf__ T* x1_1, uint16_t loopTimes, int64_t stride,
                                                     int64_t rSize)
{
    uint32_t count = static_cast<uint32_t>(rSize - VL_FP32);
    AscendC::Reg::RegTensor<float> reg0, reg1, reg0_1, reg1_1, reg2, reg2_1;
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg maskOri;
    for (uint16_t i = 0; i < loopTimes; ++i) {
        AscendC::Reg::AddrReg dataOff = AscendC::Reg::CreateAddrReg<T>(i, stride);
        LoadTensorForDtypeTCallee<T>(x0, reg0, pFull, dataOff);
        LoadTensorForDtypeTCallee<T>(x0_1, reg0_1, pMask, dataOff);

        LoadTensorForDtypeTCallee<T>(x1, reg1, pFull, dataOff);
        LoadTensorForDtypeTCallee<T>(x1_1, reg1_1, pMask, dataOff);

        AscendC::Reg::Mul(reg2, reg0, reg1, pFull);
        AscendC::Reg::Mul(reg2_1, reg0_1, reg1_1, pMask);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        Add<float, AscendC::Reg::MaskMergeMode::MERGING>(reg2, reg2, reg2_1, pMask);
#else
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(reg2_1, reg2, reg2_1, pMask);
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(reg2, reg2_1, pMask);
#endif
        Reduce<AscendC::Reg::ReduceType::SUM>(reg2, reg2, pFull);
        Duplicate(reg2, reg2, pFull);

        Sub(reg0, reg0, reg2, pFull);
        StoreTensorForDtypeTCallee<T>(dst, reg0, pFull, dataOff);

        Sub(reg0_1, reg0_1, reg2, pMask);
        StoreTensorForDtypeTCallee<T>(dst + VL_FP32, reg0_1, pMask, dataOff);
    }
}

// NormCompute 块的 UB 地址束（11 个指针，均 32B 对齐，由宿主按 tile 布局计算）
template <typename T>
struct ArFullLoadNormComputeAddr {
    __ubuf__ float* sumBase; // reduceSumTemp 基址（块内 dst 每轮外层循环由此重定位）
    __ubuf__ T* foldSrcX0A;  // 折叠段 X0 A 半基址
    __ubuf__ T* foldSrcX0B;  // 折叠段 X0 B 半基址
    __ubuf__ T* tailSrcX0A;  // 尾块折叠段 X0 A 半基址
    __ubuf__ T* tailSrcX0B;  // 尾块折叠段 X0 B 半基址
    __ubuf__ T* unFoldX0;    // 非折叠段 X0 基址
    __ubuf__ T* foldSrcX1A;
    __ubuf__ T* foldSrcX1B;
    __ubuf__ T* tailSrcX1A;
    __ubuf__ T* tailSrcX1B;
    __ubuf__ T* unFoldX1;
};

// NormCompute 块的循环形状与步长（宿主按 tiling 一次性算好）
struct ArFullLoadNormComputeShape {
    uint16_t outerLoopTimes;     // = aSize
    uint16_t mainFoldLoopTimes;  // 折叠段内层循环次数
    uint16_t tailFoldLoopTimes;  // 尾块折叠段内层循环次数
    uint16_t unFoldLoopTimes;    // 非折叠段内层循环次数
    uint32_t tailFoldElemCount;  // 尾块折叠段有效元素数
    uint32_t outerLoopStride;    // 行步长（元素）
    uint32_t innerLoopStride;    // = VL_FP32
    uint32_t outerLoopDstStride; // 归约结果在 reduceSumTemp 上的行步长
};

template <typename T>
__simd_vf__ inline void ArFullLoadNormComputeVF(const ArFullLoadNormComputeAddr<T> addr,
                                                const ArFullLoadNormComputeShape shape)
{
    __ubuf__ float* sumBase = addr.sumBase;
    __ubuf__ T* foldSrcX0A = addr.foldSrcX0A;
    __ubuf__ T* foldSrcX0B = addr.foldSrcX0B;
    __ubuf__ T* tailSrcX0A = addr.tailSrcX0A;
    __ubuf__ T* tailSrcX0B = addr.tailSrcX0B;
    __ubuf__ T* unFoldX0 = addr.unFoldX0;
    __ubuf__ T* foldSrcX1A = addr.foldSrcX1A;
    __ubuf__ T* foldSrcX1B = addr.foldSrcX1B;
    __ubuf__ T* tailSrcX1A = addr.tailSrcX1A;
    __ubuf__ T* tailSrcX1B = addr.tailSrcX1B;
    __ubuf__ T* unFoldX1 = addr.unFoldX1;
    const uint16_t outerLoopTimes = shape.outerLoopTimes;
    const uint16_t tailFoldLoopTimes = shape.tailFoldLoopTimes;
    const uint32_t tailFoldElemCount = shape.tailFoldElemCount;
    const uint16_t mainFoldLoopTimes = shape.mainFoldLoopTimes;
    const uint16_t unFoldLoopTimes = shape.unFoldLoopTimes;
    const uint32_t outerLoopStride = shape.outerLoopStride;
    const uint32_t innerLoopStride = shape.innerLoopStride;
    const uint32_t outerLoopDstStride = shape.outerLoopDstStride;

    __ubuf__ float* dst;

    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::UnalignRegForStore UReg;

    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        dst = sumBase + i * outerLoopDstStride;
        for (uint16_t j = 0; j < mainFoldLoopTimes; ++j) {
            AscendC::Reg::RegTensor<float> reg0, reg1, reg0_1, reg1_1, reg2, reg2_1;
            AscendC::Reg::AddrReg dataOff = AscendC::Reg::CreateAddrReg<T>(i, outerLoopStride, j, innerLoopStride);
            LoadTensorForDtypeTCallee<T>(foldSrcX0A, reg0, pFull, dataOff);
            LoadTensorForDtypeTCallee<T>(foldSrcX0B, reg1, pFull, dataOff);

            LoadTensorForDtypeTCallee<T>(foldSrcX1A, reg0_1, pFull, dataOff);
            LoadTensorForDtypeTCallee<T>(foldSrcX1B, reg1_1, pFull, dataOff);

            AscendC::Reg::Mul(reg2, reg0, reg0_1, pFull);
            AscendC::Reg::Mul(reg2_1, reg1, reg1_1, pFull);
            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(reg2, reg2, reg2_1, pFull);
            Reduce<AscendC::Reg::ReduceType::SUM>(reg2, reg2, pFull);
            AscendC::Reg::StoreUnAlign((__ubuf__ float*&)dst, reg2, UReg, 1);
        }
        for (uint16_t j = 0; j < tailFoldLoopTimes; ++j) {
            uint32_t count = static_cast<uint32_t>(tailFoldElemCount);
            AscendC::Reg::RegTensor<float> reg0, reg1, reg0_1, reg1_1, reg2, reg2_1;

            AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);

            AscendC::Reg::AddrReg dataOff = AscendC::Reg::CreateAddrReg<T>(i, outerLoopStride, j, innerLoopStride);
            LoadTensorForDtypeTCallee<T>(tailSrcX0A, reg0, pFull, dataOff);
            LoadTensorForDtypeTCallee<T>(tailSrcX0B, reg1, pMask, dataOff);

            LoadTensorForDtypeTCallee<T>(tailSrcX1A, reg0_1, pFull, dataOff);
            LoadTensorForDtypeTCallee<T>(tailSrcX1B, reg1_1, pMask, dataOff);

            AscendC::Reg::Mul(reg2, reg0, reg0_1, pFull);
            AscendC::Reg::Mul(reg2_1, reg1, reg1_1, pMask);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            Add<float, AscendC::Reg::MaskMergeMode::MERGING>(reg2, reg2, reg2_1, pMask);
#else
            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(reg2_1, reg2, reg2_1, pMask);
            Move<float, AscendC::Reg::MaskMergeMode::MERGING>(reg2, reg2_1, pMask);
#endif
            Reduce<AscendC::Reg::ReduceType::SUM>(reg2, reg2, pFull);
            AscendC::Reg::StoreUnAlign((__ubuf__ float*&)dst, reg2, UReg, 1);
        }
        for (uint16_t j = 0; j < unFoldLoopTimes; ++j) {
            AscendC::Reg::RegTensor<float> reg0, reg1, reg0_1;
            AscendC::Reg::AddrReg dataOff = AscendC::Reg::CreateAddrReg<T>(i, outerLoopStride, j, innerLoopStride);
            LoadTensorForDtypeTCallee<T>(unFoldX0, reg0, pFull, dataOff);
            LoadTensorForDtypeTCallee<T>(unFoldX1, reg0_1, pFull, dataOff);

            AscendC::Reg::Mul(reg1, reg0, reg0_1, pFull);
            Reduce<AscendC::Reg::ReduceType::SUM>(reg1, reg1, pFull);
            AscendC::Reg::StoreUnAlign((__ubuf__ float*&)dst, reg1, UReg, 1);
        }
        AscendC::Reg::StoreUnAlignPost((__ubuf__ float*&)dst, UReg, 0);
    }
}

template <typename T>
__simd_vf__ inline void ArFullLoadPostSmallVF(__ubuf__ T* dst, __ubuf__ T* x0, __ubuf__ T* x1, __ubuf__ float* sumTmp,
                                              uint16_t loopTimes, int64_t stride, int64_t rSize, uint16_t rLoopCount,
                                              uint16_t oriR, uint16_t oriRAligned)
{
    uint32_t count = static_cast<uint32_t>(rSize);
    AscendC::Reg::RegTensor<float> reg0, reg1, reg2;
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg maskOri;
    for (uint16_t i = 0; i < loopTimes; ++i) {
        AscendC::Reg::AddrReg arOff0 = AscendC::Reg::CreateAddrReg<float>(i, stride);
        LoadAlign(reg0, sumTmp, arOff0);
        Reduce<AscendC::Reg::ReduceType::SUM>(reg1, reg0, pMask);
        Duplicate(reg2, reg1, pFull);
        uint32_t sreg0 = static_cast<uint32_t>(oriR);
        for (uint16_t j = 0; j < rLoopCount; ++j) {
            maskOri = AscendC::Reg::UpdateMask<float>(sreg0);
            AscendC::Reg::AddrReg dataOff = AscendC::Reg::CreateAddrReg<T>(i, oriRAligned, j, VL_FP32);
            LoadTensorForDtypeTCallee<T>(x0, reg1, maskOri, dataOff);
            AscendC::Reg::Sub(reg1, reg1, reg2, maskOri);
            StoreTensorForDtypeTCallee<T>(dst, reg1, maskOri, dataOff);
        }
    }
}

template <typename T>
__simd_vf__ inline void ArFullLoadPostLargeVF(__ubuf__ T* dst, __ubuf__ T* x0, __ubuf__ float* sumTmpA,
                                              __ubuf__ float* sumTmpB, uint16_t loopTimes, int64_t stride,
                                              int64_t rSize, uint16_t rLoopCount, uint16_t oriR, uint16_t oriRAligned)
{
    uint32_t count = static_cast<uint32_t>(rSize - VL_FP32);
    AscendC::Reg::RegTensor<float> reg0, reg1, reg2;
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg maskOri;
    for (uint16_t i = 0; i < loopTimes; ++i) {
        AscendC::Reg::AddrReg arOff1 = AscendC::Reg::CreateAddrReg<float>(i, stride);
        LoadAlign(reg0, sumTmpA, arOff1);
        AscendC::Reg::AddrReg arOff2 = AscendC::Reg::CreateAddrReg<float>(i, stride);
        LoadAlign(reg1, sumTmpB, arOff2);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        Add<float, AscendC::Reg::MaskMergeMode::MERGING>(reg0, reg0, reg1, pMask);
#else
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(reg1, reg0, reg1, pMask);
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(reg0, reg1, pMask);
#endif
        Reduce<AscendC::Reg::ReduceType::SUM>(reg2, reg0, pFull);
        Duplicate(reg2, reg2, pFull);
        uint32_t sreg0 = static_cast<uint32_t>(oriR);
        for (uint16_t j = 0; j < rLoopCount; ++j) {
            maskOri = AscendC::Reg::UpdateMask<float>(sreg0);
            AscendC::Reg::AddrReg dataOff = AscendC::Reg::CreateAddrReg<T>(i, oriRAligned, j, VL_FP32);
            LoadTensorForDtypeTCallee<T>(x0, reg1, maskOri, dataOff);
            AscendC::Reg::Sub(reg1, reg1, reg2, maskOri);
            StoreTensorForDtypeTCallee<T>(dst, reg1, maskOri, dataOff);
        }
    }
}

// ARSmallR：CalcReduceSum / CalcOutput

template <typename T>
__simd_vf__ inline void ArSmallRCalcReduceSumComputeVF(__ubuf__ float* tmpAddr, __ubuf__ T* x0Local,
                                                       __ubuf__ T* x1Local, uint32_t tileA0Len, uint16_t curTileRLenVl,
                                                       uint16_t loopA0Num, uint32_t curTileA0Len)
{
    RegTensor<float> x0Reg;
    RegTensor<float> x1Reg;

    MaskReg pregMask;
    uint32_t sreg = curTileA0Len;

    for (uint16_t k = 0; k < loopA0Num; k++) {
        pregMask = UpdateMask<float>(sreg);
        for (uint16_t i = 0; i < curTileRLenVl; i++) {
            AscendC::Reg::AddrReg dataOff = AscendC::Reg::CreateAddrReg<T>(k, VL_FP32, i, tileA0Len);
            LoadTensorForDtypeTCallee<T>(x0Local, x0Reg, pregMask, dataOff);
            LoadTensorForDtypeTCallee<T>(x1Local, x1Reg, pregMask, dataOff);

            Mul(x0Reg, x0Reg, x1Reg, pregMask);
            AscendC::Reg::AddrReg dstOff = AscendC::Reg::CreateAddrReg<float>(k, VL_FP32, i, tileA0Len);
            StoreAlign(tmpAddr, x0Reg, dstOff, pregMask);
        }
    }
}

// 块内类成员 tilingData_->tileA0Len 由宿主取值后经 tileA0Len 传入，
// 类内 static constexpr xToFp32_ 等价展开为 IsSameType<T, float>::value
template <typename T>
__simd_vf__ inline void ArSmallRCalcOutputComputeVF(__ubuf__ float* xSumLocal, __ubuf__ T* tmpAddrTy,
                                                    __ubuf__ T* x0Local, uint32_t tileA0Len, uint16_t curTileRLenVl,
                                                    uint16_t loopA0Num, uint32_t curTileA0Len)
{
    RegTensor<float> x0Reg;
    RegTensor<float> sumReg;

    MaskReg pregMask;
    uint32_t sreg = curTileA0Len;
    uint32_t tileA0LenLocal = tileA0Len;
    for (uint16_t k = 0; k < loopA0Num; k++) {
        pregMask = UpdateMask<float>(sreg);
        AscendC::Reg::AddrReg arOff3 = AscendC::Reg::CreateAddrReg<float>(k, VL_FP32);
        LoadAlign<float, LoadDist::DIST_NORM>(sumReg, xSumLocal, arOff3);
        for (uint16_t i = 0; i < curTileRLenVl; i++) {
            AscendC::Reg::AddrReg dataOff = AscendC::Reg::CreateAddrReg<T>(k, VL_FP32, i, tileA0LenLocal);
            LoadTensorForDtypeTCallee<T>(x0Local, x0Reg, pregMask, dataOff);

            Sub(x0Reg, x0Reg, sumReg, pregMask);

            if constexpr (IsSameType<T, float>::value) {
                Reg::StoreAlign(tmpAddrTy, x0Reg, dataOff, pregMask);
            } else { // fp16、bf16
                RegTensor<T> xFp16;
                Reg::Cast<T, float, castTraitFp32ToFp16>(xFp16, x0Reg, pregMask);
                Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(tmpAddrTy, xFp16, dataOff, pregMask);
            }
        }
    }
}

} // namespace ConfusionSoftmaxGradOps

#endif // ASCENDC_CONFUSION_SOFTMAX_GRAD_VF_H_
