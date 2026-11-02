/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file log_softmax_grad_vf.h
 * \brief Register-level vector functions (__simd_vf__) for LogSoftmaxGrad on Ascend 950.
 *
 * These __simd_vf__ functions operate on UB addresses and scalar arguments.
 * GM transfers, queue management, and dispatch are handled by the caller.
 *
 * Note: VF 体内禁止调用 __aicore__ 标记的宿主函数（如 CeilDivision），
 * 块内此类循环次数计算已展开为等价算术 (ubFactor + VL_FP32 - 1) / VL_FP32（分母为
 * 非零常量，与 CeilDivision 的 (num1 + num2 - 1) / num2 分支完全等价）。
 */

#ifndef ASCENDC_LOG_SOFTMAX_GRAD_VF_H_
#define ASCENDC_LOG_SOFTMAX_GRAD_VF_H_

#include "../log_softmax_grad_base.h"

namespace LogSoftmaxGradOps {
using namespace AscendC;
using namespace AscendC::Reg;

// ---------------------------------------------------------------------------
// __simd_callee__ helpers：dtype 自适应 Load/Store（仅被本文件 VF 体内调用）。
// ---------------------------------------------------------------------------

// LogSoftmaxGradARSmallR<T>::LoadTensorForDtypeT /
// LogSoftmaxGradARARecompute<T>::LoadTensorForDtypeT（三者逻辑一致，
// ARSmallR 版的 xToFp32_ == IsSameType<T, float>::value 等价展开）
template <typename T>
__simd_callee__ inline void LoadTensorForDtypeT(__ubuf__ T* src, RegTensor<float>& dst, MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, float>::value) {
        LoadAlign<float, LoadDist::DIST_NORM>(dst, (__ubuf__ float*)src + offset);
    } else { // fp16、bf16
        RegTensor<T> xFp16;
        LoadAlign<T, LoadDist::DIST_UNPACK_B16>(xFp16, ((__ubuf__ T*)src + offset));
        Cast<float, T, castTraitFp16ToFp32>(dst, xFp16, preg);
    }
}

template <typename T>
__simd_callee__ inline void LoadTensorForDtypeTIn(__ubuf__ T* src, RegTensor<float>& dst, MaskReg& preg,
                                                  uint32_t offset)
{
    if constexpr (IsSameType<T, float>::value) {
        LoadAlign<float, LoadDist::DIST_NORM>(dst, (__ubuf__ float*)src + offset);
    } else { // fp16、bf16
        RegTensor<T> xFp16;
        LoadAlign<T, LoadDist::DIST_UNPACK_B16>(xFp16, ((__ubuf__ T*)src + offset));
        Cast<float, T, castTraitFp16ToFp32>(dst, xFp16, preg);
    }
}

template <typename T>
__simd_callee__ inline void StoreTensorForDtypeTOut(__ubuf__ T* dst, RegTensor<float>& src, MaskReg& preg,
                                                    uint32_t offset)
{
    if constexpr (IsSameType<T, float>::value) {
        StoreAlign<T, StoreDist::DIST_NORM>(dst + offset, src, preg);
    } else {
        RegTensor<T> xFp16;
        Cast<T, float, castTraitFp32ToFp16>(xFp16, src, preg);
        StoreAlign<T, StoreDist::DIST_PACK_B32>(dst + offset, xFp16, preg);
    }
}

// AddrReg 重载: 地址由硬件地址寄存器步进, 消除逐次乘加寻址(VF 体内热路径)
template <typename T>
__simd_callee__ inline void LoadTensorForDtypeTIn(__ubuf__ T* src, RegTensor<float>& dst, MaskReg& preg,
                                                  const AscendC::Reg::AddrReg& addrReg)
{
    if constexpr (IsSameType<T, float>::value) {
        LoadAlign<float, LoadDist::DIST_NORM>(dst, (__ubuf__ float*)src, addrReg);
    } else { // fp16、bf16
        RegTensor<T> xFp16;
        LoadAlign<T, LoadDist::DIST_UNPACK_B16>(xFp16, ((__ubuf__ T*)src), addrReg);
        Cast<float, T, castTraitFp16ToFp32>(dst, xFp16, preg);
    }
}

template <typename T>
__simd_callee__ inline void StoreTensorForDtypeTOut(__ubuf__ T* dst, RegTensor<float>& src, MaskReg& preg,
                                                    const AscendC::Reg::AddrReg& addrReg)
{
    if constexpr (IsSameType<T, float>::value) {
        StoreAlign<T, StoreDist::DIST_NORM>(dst, src, addrReg, preg);
    } else {
        RegTensor<T> xFp16;
        Cast<T, float, castTraitFp32ToFp16>(xFp16, src, preg);
        StoreAlign<T, StoreDist::DIST_PACK_B32>(dst, xFp16, addrReg, preg);
    }
}

// ---------------------------------------------------------------------------
// ArRecompute：CalculateOut / Cast / FoldBlock / UpdateCache
// ---------------------------------------------------------------------------

// 类内 static constexpr xToFp32_/yToFp32_ 等价展开为 !IsSameType/IsSameType 判断，
// 块内 CeilDivision 为 __aicore__ 宿主函数，展开为等价算术
template <typename T>
__simd_vf__ inline void ArRecomputeCalculateOutVF(__ubuf__ T* yPtr, __ubuf__ T* xPtr, __ubuf__ T* gradPtr,
                                                  __ubuf__ float* gradSumPtr, uint32_t ubFactor)
{
    Reg::RegTensor<T> xRegFp16, gradRegFp16;
    Reg::RegTensor<float> sumReg, xRegFp32, gradRegFp32, expReg, vreg0, vreg1;
    Reg::RegTensor<T> vreg2;
    Reg::MaskReg mask;

    uint32_t width = ubFactor;
    uint16_t repeatTimes = (ubFactor + VL_FP32 - 1) / VL_FP32; // CeilDivision(ubFactor, VL_FP32) 等价展开

    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(sumReg, gradSumPtr);

    for (uint16_t j = 0; j < repeatTimes; j++) {
        mask = Reg::UpdateMask<float>(width);
        auto gradAddr = gradPtr + j * VL_FP32;
        auto xAddr = xPtr + j * VL_FP32;
        auto yAddr = yPtr + j * VL_FP32;

        if constexpr (!IsSameType<T, float>::value) {
            Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(xRegFp16, xAddr);
            Reg::Cast<float, T, castTraitFp16ToFp32>(xRegFp32, xRegFp16, mask);
            Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(gradRegFp16, gradAddr);
            Reg::Cast<float, T, castTraitFp16ToFp32>(gradRegFp32, gradRegFp16, mask);
        } else {
            Reg::LoadAlign(xRegFp32, xAddr);
            Reg::LoadAlign(gradRegFp32, gradAddr);
        }

        Reg::Exp(expReg, xRegFp32, mask);
        Reg::Mul(vreg0, expReg, sumReg, mask);
        Reg::Sub(vreg1, gradRegFp32, vreg0, mask);

        if constexpr (IsSameType<T, float>::value) {
            Reg::StoreAlign(yAddr, vreg1, mask);
        } else {
            Reg::Cast<T, float, castTraitFp32ToFp16>(vreg2, vreg1, mask);
            Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(yAddr, vreg2, mask);
        }
    }
}

// 类内 static constexpr xToFp32_ 等价展开为 !IsSameType<T, float>::value，
// 块内 CeilDivision 为 __aicore__ 宿主函数，展开为等价算术
template <typename T>
__simd_vf__ inline void ArRecomputeCastVF(__ubuf__ float* gradFp32Ptr, __ubuf__ T* gradPtr, uint32_t ubFactor)
{
    Reg::RegTensor<T> vreg0;
    Reg::RegTensor<float> vreg1, vreg2, vreg3;
    Reg::MaskReg mask;

    uint32_t width = ubFactor;
    uint16_t repeatTimes = (ubFactor + VL_FP32 - 1) / VL_FP32; // CeilDivision(ubFactor, VL_FP32) 等价展开

    for (uint16_t j = 0; j < repeatTimes; j++) {
        mask = Reg::UpdateMask<float>(width);
        auto gradAddr = gradPtr + j * VL_FP32;
        auto gradFp32Addr = gradFp32Ptr + j * VL_FP32;

        if constexpr (!IsSameType<T, float>::value) {
            Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(vreg0, gradAddr);
            Reg::Cast<float, T, castTraitFp16ToFp32>(vreg1, vreg0, mask);
        } else {
            Reg::LoadAlign(vreg1, gradAddr);
        }

        Reg::StoreAlign(gradFp32Addr, vreg1, mask);
    }
}

// 类内 static constexpr xToFp32_ 等价展开为 !IsSameType<T, float>::value，
// 块内 CeilDivision 为 __aicore__ 宿主函数，展开为等价算术
template <typename T>
__simd_vf__ inline void ArRecomputeFoldBlockVF(__ubuf__ float* grad1Fp32Ptr, __ubuf__ T* grad2Ptr, uint32_t ubFactor)
{
    Reg::RegTensor<T> vreg0;
    Reg::RegTensor<float> vreg1, vreg2, vreg3;
    Reg::MaskReg mask;
    Reg::MaskReg maskFull = Reg::CreateMask<float, Reg::MaskPattern::ALL>();

    uint16_t foldTimes = (ubFactor + VL_FP32 - 1) / VL_FP32; // CeilDivision(ubFactor, VL_FP32) 等价展开

    uint32_t width = ubFactor;
    for (uint16_t j = 0; j < foldTimes; j++) {
        mask = Reg::UpdateMask<float>(width);
        auto grad1Addr = grad1Fp32Ptr + j * VL_FP32;
        auto grad2Addr = grad2Ptr + j * VL_FP32;

        if constexpr (!IsSameType<T, float>::value) {
            Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(vreg0, grad2Addr);
            Reg::Cast<float, T, castTraitFp16ToFp32>(vreg2, vreg0, mask);
        } else {
            Reg::LoadAlign(vreg2, grad2Addr);
        }

        Reg::LoadAlign(vreg1, grad1Addr);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        Reg::Add<float, Reg::MaskMergeMode::MERGING>(vreg1, vreg1, vreg2, mask);
#else
        Reg::Add(vreg3, vreg1, vreg2, mask);
        Reg::Move<float, Reg::MaskMergeMode::MERGING>(vreg1, vreg3, mask);
#endif

        Reg::StoreAlign(grad1Addr, vreg1, maskFull);
    }
}

__simd_vf__ inline void ArRecomputeUpdateCacheVF(__ubuf__ float* dst, __ubuf__ float* cache, __ubuf__ float* src,
                                                 uint16_t outerLoopTimes, uint16_t innerLoopTimes,
                                                 uint32_t outerLoopStride, uint32_t innerLoopStride, int64_t count)
{
    uint32_t sreg = static_cast<uint32_t>(count);
    Reg::RegTensor<float> aReg, bReg;
    Reg::MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        pMask = Reg::UpdateMask<float>(sreg);
        AscendC::Reg::AddrReg arsrc = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride);
        LoadAlign(aReg, (__ubuf__ float*)src, arsrc);
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            AscendC::Reg::AddrReg ardst2d = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride, j, innerLoopStride);
            LoadAlign(bReg, (__ubuf__ float*)dst, ardst2d);
            Reg::Add<float, Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
        }
        AscendC::Reg::AddrReg arcache = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride);
        Reg::StoreAlign((__ubuf__ float*)cache, aReg, arcache, pMask);
    }
}

// ---------------------------------------------------------------------------
// AR FullLoad：NormCompute / NormComputePostWithMul / NormComputePost
// ---------------------------------------------------------------------------

// 块内 dst 每轮外层循环由 reduceSumTempTensor.GetPhyAddr() 重定位，
// 由包装取值后经 sumBase 传入并在 VF 体内重定位
template <typename T>
__simd_vf__ inline void ArFullLoadNormComputeVF(__ubuf__ float* sumBase, __ubuf__ T* foldGradA, __ubuf__ T* foldGradB,
                                                __ubuf__ T* tailGradA, __ubuf__ T* tailGradB, __ubuf__ T* unFoldGrad,
                                                uint16_t outerLoopTimes, uint16_t mainFoldLoopTimes,
                                                uint16_t tailFoldLoopTimes, uint16_t unFoldLoopTimes,
                                                uint32_t outerLoopStride, uint32_t innerLoopStride,
                                                uint32_t outerLoopDstStride, uint32_t tailFoldElemCount)
{
    __ubuf__ float* dst = (__ubuf__ float*)sumBase;
    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::UnalignRegForStore UReg;

    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        dst = (__ubuf__ float*)sumBase + i * outerLoopDstStride;
        for (uint16_t j = 0; j < mainFoldLoopTimes; ++j) {
            AscendC::Reg::RegTensor<float> reg0, reg1, reg2;
            AscendC::Reg::AddrReg arfoldGradA2d = AscendC::Reg::CreateAddrReg<T>(i, outerLoopStride, j,
                                                                                 innerLoopStride);
            LoadTensorForDtypeTIn(foldGradA, reg0, pFull, arfoldGradA2d);
            AscendC::Reg::AddrReg arfoldGradB2d = AscendC::Reg::CreateAddrReg<T>(i, outerLoopStride, j,
                                                                                 innerLoopStride);
            LoadTensorForDtypeTIn(foldGradB, reg1, pFull, arfoldGradB2d);

            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(reg0, reg0, reg1, pFull);
            Reduce<AscendC::Reg::ReduceType::SUM>(reg2, reg0, pFull);
            AscendC::Reg::StoreUnAlign((__ubuf__ float*&)dst, reg2, UReg, 1);
        }
        for (uint16_t j = 0; j < tailFoldLoopTimes; ++j) {
            uint32_t count = static_cast<uint32_t>(tailFoldElemCount);
            AscendC::Reg::RegTensor<float> reg0, reg1, reg2;
            AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);

            AscendC::Reg::AddrReg artailGradA2d = AscendC::Reg::CreateAddrReg<T>(i, outerLoopStride, j,
                                                                                 innerLoopStride);
            LoadTensorForDtypeTIn(tailGradA, reg0, pFull, artailGradA2d);
            AscendC::Reg::AddrReg artailGradB2d = AscendC::Reg::CreateAddrReg<T>(i, outerLoopStride, j,
                                                                                 innerLoopStride);
            LoadTensorForDtypeTIn(tailGradB, reg1, pMask, artailGradB2d);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            Add<float, AscendC::Reg::MaskMergeMode::MERGING>(reg0, reg0, reg1, pMask);
#else
            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(reg1, reg0, reg1, pMask);
            Move<float, AscendC::Reg::MaskMergeMode::MERGING>(reg0, reg1, pMask);
#endif
            Reduce<AscendC::Reg::ReduceType::SUM>(reg2, reg0, pFull);
            AscendC::Reg::StoreUnAlign((__ubuf__ float*&)dst, reg2, UReg, 1);
        }
        for (uint16_t j = 0; j < unFoldLoopTimes; ++j) {
            AscendC::Reg::RegTensor<float> reg0, reg1;
            AscendC::Reg::AddrReg arunFoldGrad2d = AscendC::Reg::CreateAddrReg<T>(i, outerLoopStride, j,
                                                                                  innerLoopStride);
            LoadTensorForDtypeTIn(unFoldGrad, reg0, pFull, arunFoldGrad2d);

            Reduce<AscendC::Reg::ReduceType::SUM>(reg1, reg0, pFull);
            AscendC::Reg::StoreUnAlign((__ubuf__ float*&)dst, reg1, UReg, 1);
        }
        AscendC::Reg::StoreUnAlignPost((__ubuf__ float*&)dst, UReg, 0);
    }
}

template <typename T>
__simd_vf__ inline void ArFullLoadPostWithMulSmallVF(__ubuf__ T* dst, __ubuf__ T* grad, __ubuf__ T* x,
                                                     uint16_t loopTimes, uint32_t rAligned, uint32_t rSize)
{
    uint32_t count = static_cast<uint32_t>(rSize);
    AscendC::Reg::RegTensor<float> reg0, reg1, reg2;
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg maskOri;
    for (uint16_t i = 0; i < loopTimes; ++i) {
        AscendC::Reg::AddrReg argrad = AscendC::Reg::CreateAddrReg<T>(i, rAligned);
        LoadTensorForDtypeTIn(grad, reg0, pMask, argrad);
        AscendC::Reg::AddrReg arx = AscendC::Reg::CreateAddrReg<T>(i, rAligned);
        LoadTensorForDtypeTIn(x, reg1, pMask, arx);

        Reduce<AscendC::Reg::ReduceType::SUM>(reg2, reg0, pMask);
        Duplicate(reg2, reg2, pFull);

        Exp(reg1, reg1, pMask);
        Mul(reg1, reg1, reg2, pMask);
        Sub(reg1, reg0, reg1, pMask);

        AscendC::Reg::AddrReg ardst = AscendC::Reg::CreateAddrReg<float>(i, rAligned);
        StoreTensorForDtypeTOut(dst, reg1, pMask, ardst);
    }
}

template <typename T>
__simd_vf__ inline void ArFullLoadPostWithMulLargeVF(__ubuf__ T* dst, __ubuf__ T* grad, __ubuf__ T* grad_1,
                                                     __ubuf__ T* x, __ubuf__ T* x_1, uint16_t loopTimes,
                                                     uint32_t rAligned, uint32_t rSize)
{
    uint32_t count = static_cast<uint32_t>(rSize - VL_FP32);
    AscendC::Reg::RegTensor<float> reg0, reg1, regExp, reg0_1, reg1_1, reg2, reg2_1, reg2_2;
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg maskOri;
    for (uint16_t i = 0; i < loopTimes; ++i) {
        AscendC::Reg::AddrReg argrad = AscendC::Reg::CreateAddrReg<T>(i, rAligned);
        LoadTensorForDtypeTIn(grad, reg0, pFull, argrad);
        AscendC::Reg::AddrReg arx = AscendC::Reg::CreateAddrReg<T>(i, rAligned);
        LoadTensorForDtypeTIn(x, reg1, pFull, arx);
        AscendC::Reg::AddrReg argrad_1 = AscendC::Reg::CreateAddrReg<T>(i, rAligned);
        LoadTensorForDtypeTIn(grad_1, reg0_1, pMask, argrad_1);
        AscendC::Reg::AddrReg arx_1 = AscendC::Reg::CreateAddrReg<T>(i, rAligned);
        LoadTensorForDtypeTIn(x_1, reg1_1, pMask, arx_1);

        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(reg2_1, reg0, pFull);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        Add<float, AscendC::Reg::MaskMergeMode::MERGING>(reg0, reg0, reg0_1, pMask);
#else
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(reg2_2, reg0, reg0_1, pMask);
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(reg0, reg2_2, pMask);
#endif
        Reduce<AscendC::Reg::ReduceType::SUM>(reg2, reg0, pFull);
        Duplicate(reg2, reg2, pFull);

        Exp(regExp, reg1, pFull);
        Mul(reg1, regExp, reg2, pFull);
        Sub(reg1, reg2_1, reg1, pFull);
        AscendC::Reg::AddrReg ardst = AscendC::Reg::CreateAddrReg<float>(i, rAligned);
        StoreTensorForDtypeTOut(dst, reg1, pFull, ardst);

        Exp(regExp, reg1_1, pMask);
        Mul(reg1_1, regExp, reg2, pMask);
        Sub(reg1_1, reg0_1, reg1_1, pMask);
        AscendC::Reg::AddrReg ardst2 = AscendC::Reg::CreateAddrReg<float>(i, rAligned);
        StoreTensorForDtypeTOut(dst + VL_FP32, reg1_1, pMask, ardst2);
    }
}

template <typename T>
__simd_vf__ inline void ArFullLoadPostSmallVF(__ubuf__ T* dst, __ubuf__ T* grad, __ubuf__ T* x, __ubuf__ float* sumTmp,
                                              uint16_t loopTimes, int64_t stride, int64_t rSize, uint16_t rLoopCount,
                                              uint16_t oriR, uint16_t oriRAligned)
{
    uint32_t count = static_cast<uint32_t>(rSize);
    AscendC::Reg::RegTensor<float> reg0, reg1, reg2, regExp;
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg maskOri;
    for (uint16_t i = 0; i < loopTimes; ++i) {
        LoadAlign(reg0, (__ubuf__ float*)sumTmp + i * static_cast<uint32_t>(stride));
        Reduce<AscendC::Reg::ReduceType::SUM>(reg1, reg0, pMask);
        Duplicate(reg2, reg1, pFull);

        uint32_t sreg0 = static_cast<uint32_t>(oriR);
        for (uint16_t j = 0; j < rLoopCount; ++j) {
            maskOri = AscendC::Reg::UpdateMask<float>(sreg0);
            uint32_t offset = j * VL_FP32 + i * oriRAligned;
            LoadTensorForDtypeTIn(grad, reg0, maskOri, offset);
            LoadTensorForDtypeTIn(x, reg1, maskOri, offset);
            Exp(regExp, reg1, maskOri);
            Mul(reg1, regExp, reg2, maskOri);
            Sub(reg1, reg0, reg1, maskOri);
            StoreTensorForDtypeTOut(dst, reg1, maskOri, offset);
        }
    }
}

template <typename T>
__simd_vf__ inline void ArFullLoadPostLargeVF(__ubuf__ T* dst, __ubuf__ T* grad, __ubuf__ T* x, __ubuf__ float* sumTmpA,
                                              __ubuf__ float* sumTmpB, uint16_t loopTimes, int64_t stride,
                                              int64_t rSize, uint16_t rLoopCount, uint16_t oriR, uint16_t oriRAligned)
{
    uint32_t count = static_cast<uint32_t>(rSize - VL_FP32);
    AscendC::Reg::RegTensor<float> reg0, reg1, reg2, regExp;
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg maskOri;
    for (uint16_t i = 0; i < loopTimes; ++i) {
        AscendC::Reg::AddrReg arsumTmpA = AscendC::Reg::CreateAddrReg<float>(i, stride);
        LoadAlign(reg0, (__ubuf__ float*)sumTmpA, arsumTmpA);
        AscendC::Reg::AddrReg arsumTmpB = AscendC::Reg::CreateAddrReg<float>(i, stride);
        LoadAlign(reg1, (__ubuf__ float*)sumTmpB, arsumTmpB);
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
            uint32_t offset = j * VL_FP32 + i * oriRAligned;

            LoadTensorForDtypeTIn(grad, reg0, maskOri, offset);
            LoadTensorForDtypeTIn(x, reg1, maskOri, offset);

            Exp(regExp, reg1, maskOri);
            Mul(reg1, regExp, reg2, maskOri);
            Sub(reg1, reg0, reg1, maskOri);
            StoreTensorForDtypeTOut(dst, reg1, maskOri, offset);
        }
    }
}

// ---------------------------------------------------------------------------
// ARSmallR：CalcReduceSum / CalcOutput
// ---------------------------------------------------------------------------

template <typename T>
__simd_vf__ inline void ArSmallRCalcReduceSumVF(__ubuf__ float* tmpAddr, __ubuf__ float* tmpAddr2,
                                                __ubuf__ T* gradLocal, uint32_t tileA0Len, uint16_t curTileRLenVl,
                                                uint16_t loopA0Num, uint32_t curTileA0Len)
{
    RegTensor<float> gradReg;
    RegTensor<float> xReg;

    MaskReg pregMask;
    uint32_t sreg = curTileA0Len;

    for (uint16_t k = 0; k < loopA0Num; k++) {
        pregMask = UpdateMask<float>(sreg);
        for (uint16_t i = 0; i < curTileRLenVl; i++) {
            uint32_t xOffset = i * tileA0Len + k * VL_FP32;
            LoadTensorForDtypeT(gradLocal, gradReg, pregMask, xOffset);

            StoreAlign(tmpAddr + xOffset, gradReg, pregMask);
            StoreAlign(tmpAddr2 + xOffset, gradReg, pregMask);
        }
    }
}

// 块内类成员 tilingData_->tileA0Len 由宿主取值后经 tileA0Len 传入，
// 类内 static constexpr xToFp32_ 等价展开为 IsSameType<T, float>::value
template <typename T>
__simd_vf__ inline void ArSmallRCalcOutputVF(__ubuf__ float* xSumLocal, __ubuf__ T* tmpAddrTy, __ubuf__ T* gradLocal,
                                             __ubuf__ T* xLocal, uint32_t tileA0Len, uint16_t curTileRLenVl,
                                             uint16_t loopA0Num, uint32_t curTileA0Len)
{
    RegTensor<float> gradReg;
    RegTensor<float> xReg, expReg;
    RegTensor<float> sumReg;

    MaskReg pregMask;
    uint32_t sreg = curTileA0Len;
    uint32_t tileA0LenLocal = tileA0Len;

    for (uint16_t k = 0; k < loopA0Num; k++) {
        pregMask = UpdateMask<float>(sreg);
        Reg::AddrReg arxSumLocalBrc = Reg::CreateAddrReg<float>(k, VL_FP32);
        LoadAlign<float, LoadDist::DIST_NORM>(sumReg, (__ubuf__ float*)xSumLocal, arxSumLocalBrc);
        for (uint16_t i = 0; i < curTileRLenVl; i++) {
            uint32_t xOffset = i * tileA0LenLocal + k * VL_FP32;
            LoadTensorForDtypeT(gradLocal, gradReg, pregMask, xOffset);
            LoadTensorForDtypeT(xLocal, xReg, pregMask, xOffset);

            Exp(expReg, xReg, pregMask);
            Mul(xReg, expReg, sumReg, pregMask);
            Sub(gradReg, gradReg, xReg, pregMask);

            if constexpr (IsSameType<T, float>::value) {
                Reg::StoreAlign(tmpAddrTy + xOffset, gradReg, pregMask);
            } else { // fp16、bf16
                RegTensor<T> xFp16;
                Reg::Cast<T, float, castTraitFp32ToFp16>(xFp16, gradReg, pregMask);
                Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(tmpAddrTy + xOffset, xFp16, pregMask);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ARA FullLoad：CalcReduceSum / CalcOutput
// ---------------------------------------------------------------------------

// 块外宿主局部 yLocal（源自 yMain_）经参数传入
template <typename T>
__simd_vf__ inline void AraFullLoadCalcReduceSumVF(__ubuf__ T* gradLocal, __ubuf__ float* yLocal, uint32_t tileA0Len,
                                                   uint16_t curTileRLenVl, uint16_t loopA0Num, uint32_t curTileA0Len)
{
    RegTensor<float> gradReg;
    RegTensor<float> xReg;

    MaskReg pregMask;
    uint32_t sreg = curTileA0Len;

    for (uint16_t k = 0; k < loopA0Num; k++) {
        pregMask = UpdateMask<float>(sreg);
        for (uint16_t i = 0; i < curTileRLenVl; i++) {
            uint32_t gradOffset = i * tileA0Len + k * VL_FP32;
            LoadTensorForDtypeT(gradLocal, gradReg, pregMask, gradOffset);
            StoreAlign(((__ubuf__ float*)yLocal) + gradOffset, gradReg, pregMask);
        }
    }
}

template <typename T>
__simd_vf__ inline void AraFullLoadCalcOutputVF(__ubuf__ T* yLocal, __ubuf__ float* xSumLocal, __ubuf__ T* gradLocal,
                                                __ubuf__ T* xLocal, uint32_t tileA0Len, uint16_t curTileRLenVl,
                                                uint16_t loopA0Num, uint32_t curTileA0Len)
{
    RegTensor<float> gradReg;
    RegTensor<float> xReg, expReg;
    RegTensor<float> sumReg;

    MaskReg pregMask;
    uint32_t sreg = curTileA0Len;

    for (uint16_t k = 0; k < loopA0Num; k++) {
        pregMask = UpdateMask<float>(sreg);
        Reg::AddrReg arxSumLocalBrc = Reg::CreateAddrReg<float>(k, VL_FP32);
        LoadAlign<float, LoadDist::DIST_NORM>(sumReg, (__ubuf__ float*)xSumLocal, arxSumLocalBrc);
        for (uint16_t i = 0; i < curTileRLenVl; i++) {
            uint32_t xOffset = i * tileA0Len + k * VL_FP32;
            LoadTensorForDtypeT(gradLocal, gradReg, pregMask, xOffset);
            LoadTensorForDtypeT(xLocal, xReg, pregMask, xOffset);

            Exp(expReg, xReg, pregMask);
            Mul(xReg, expReg, sumReg, pregMask);
            Sub(gradReg, gradReg, xReg, pregMask);

            if constexpr (IsSameType<T, float>::value) {
                StoreAlign(((__ubuf__ float*)yLocal) + xOffset, gradReg, pregMask);
            } else { // fp16、bf16
                RegTensor<T> xFp16;
                Cast<T, float, castTraitFp32ToFp16>(xFp16, gradReg, pregMask);
                StoreAlign<T, StoreDist::DIST_PACK_B32>(((__ubuf__ T*)yLocal) + xOffset, xFp16, pregMask);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ARA Recompute：ProcessMainBlock / ProcessFoldBlock / CalcOutput
// ---------------------------------------------------------------------------

template <typename T>
__simd_vf__ inline void AraRecomputeMainBlockVF(__ubuf__ float* dst, __ubuf__ T* grad, uint16_t loopA0Num,
                                                uint16_t outerLoopTimes, uint32_t outerLoopSrcStride,
                                                uint32_t curTileA0Len)
{
    MaskReg pregMask;
    uint32_t sreg = curTileA0Len;

    RegTensor<float> gradReg;
    RegTensor<float> xReg;

    for (uint16_t j = 0; j < loopA0Num; ++j) {
        pregMask = UpdateMask<float>(sreg);
        for (uint16_t i = 0; i < outerLoopTimes; ++i) {
            uint32_t xOffset = i * outerLoopSrcStride + j * VL_FP32;
            LoadTensorForDtypeT(grad, gradReg, pregMask, xOffset);
            StoreAlign((__ubuf__ float*)dst + xOffset, gradReg, pregMask);
        }
    }
}

template <typename T>
__simd_vf__ inline void AraRecomputeFoldBlockVF(__ubuf__ float* dst, __ubuf__ T* grad, uint16_t loopA0Num,
                                                uint16_t outerLoopTimes, uint32_t outerLoopSrcStride,
                                                uint32_t curTileA0Len)
{
    MaskReg pregMask;
    uint32_t sreg = curTileA0Len;

    RegTensor<float> grad0Reg;
    RegTensor<float> grad1Reg;

    for (uint16_t j = 0; j < loopA0Num; ++j) {
        pregMask = UpdateMask<float>(sreg);
        for (uint16_t i = 0; i < outerLoopTimes; ++i) {
            uint32_t xOffset = i * outerLoopSrcStride + j * VL_FP32;
            LoadTensorForDtypeT(grad, grad0Reg, pregMask, xOffset);
            LoadAlign(grad1Reg, (__ubuf__ float*)dst + xOffset);
            Add(grad0Reg, grad1Reg, grad0Reg, pregMask);
            StoreAlign((__ubuf__ float*)dst + xOffset, grad0Reg, pregMask);
        }
    }
}

template <typename T>
__simd_vf__ inline void AraRecomputeCalcOutputVF(__ubuf__ T* yLocal, __ubuf__ T* gradLocal, __ubuf__ T* xLocal,
                                                 __ubuf__ float* xSumLocal, uint32_t tileA0Len, uint16_t curTileRLenVl,
                                                 uint16_t loopA0Num, uint32_t curTileA0Len)
{
    RegTensor<float> gradReg;
    RegTensor<float> xReg, expReg;
    RegTensor<float> sumReg;

    MaskReg pregMask;
    uint32_t sreg = curTileA0Len;

    for (uint16_t k = 0; k < loopA0Num; k++) {
        pregMask = UpdateMask<float>(sreg);
        Reg::AddrReg arxSumLocalBrc = Reg::CreateAddrReg<float>(k, VL_FP32);
        LoadAlign<float, LoadDist::DIST_NORM>(sumReg, (__ubuf__ float*)xSumLocal, arxSumLocalBrc);
        for (uint16_t i = 0; i < curTileRLenVl; i++) {
            uint32_t xOffset = i * tileA0Len + k * VL_FP32;
            LoadTensorForDtypeT(gradLocal, gradReg, pregMask, xOffset);
            LoadTensorForDtypeT(xLocal, xReg, pregMask, xOffset);

            Exp(expReg, xReg, pregMask);
            Mul(xReg, expReg, sumReg, pregMask);
            Sub(gradReg, gradReg, xReg, pregMask);

            // copy out
            if constexpr (IsSameType<T, float>::value) {
                StoreAlign(((__ubuf__ float*)yLocal) + xOffset, gradReg, pregMask);
            } else { // fp16、bf16
                RegTensor<T> xFp16;
                Cast<T, float, castTraitFp32ToFp16>(xFp16, gradReg, pregMask);
                StoreAlign<T, StoreDist::DIST_PACK_B32>(((__ubuf__ T*)yLocal) + xOffset, xFp16, pregMask);
            }
        }
    }
}

} // namespace LogSoftmaxGradOps

#endif // ASCENDC_LOG_SOFTMAX_GRAD_VF_H_
