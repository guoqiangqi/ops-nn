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
 * \file softmax_grad_vf.h
 * \brief Register-level vector functions (__simd_vf__) for SoftmaxGrad on Ascend 950.
 *
 * These __simd_vf__ functions operate on UB addresses and scalar arguments.
 * GM transfers, queue management, and dispatch are handled by the caller.
 *
 * Note: VF 体内禁止调用 __aicore__ 标记的宿主函数（如 CeilDivision），
 * 块内此类循环次数计算已展开为等价算术 (num + VL - 1) / VL（分母为非零常量，与
 * CeilDivision 的 (num1 + num2 - 1) / num2 分支完全等价）。
 */

#ifndef ASCENDC_SOFTMAX_GRAD_VF_H_
#define ASCENDC_SOFTMAX_GRAD_VF_H_

#include "../softmax_grad_base.h"

namespace SoftmaxGradOps {
using namespace AscendC;
using namespace AscendC::Reg;

// ---------------------------------------------------------------------------
// __simd_callee__ helpers：dtype 自适应 Load/Store（仅被本文件 VF 体内调用）。
// 原为各实现类（SoftmaxGradAR / SoftmaxGradArRecompute / SoftmaxGradARSmallR /
// SoftmaxGradARA / SoftmaxGradARARecompute）的 private 成员函数，调用点全部位于
// （softmax_v2、confusion_softmax_grad 等）的同名函数为其各自命名空间下的
// 自由函数或类的私有成员，与本文件互不影响。
// ---------------------------------------------------------------------------

// SoftmaxGradARSmallR<T>::LoadTensorForDtypeT / SoftmaxGradARA<T>::LoadTensorForDtypeT /
// SoftmaxGradARARecompute<T>::LoadTensorForDtypeT（四者逻辑一致，
// ARSmallR 版的 xToFp32_ == IsSameType<T, float>::value）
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

// SoftmaxGradArRecompute<T>::StoreTensorForDtypeTOut（两者完全一致）
template <typename T>
__simd_callee__ inline void StoreTensorForDtypeTOut(__ubuf__ T* dst, AscendC::Reg::RegTensor<float>& src,
                                                    AscendC::Reg::MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, float>::value) {
        StoreAlign<T, AscendC::Reg::StoreDist::DIST_NORM>(dst + offset, src, preg);
    } else {
        AscendC::Reg::RegTensor<T> xFp16;
        Cast<T, float, castTraitFp32ToFp16>(xFp16, src, preg);
        StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst + offset, xFp16, preg);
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
__simd_callee__ inline void StoreTensorForDtypeTOut(__ubuf__ T* dst, AscendC::Reg::RegTensor<float>& src,
                                                    AscendC::Reg::MaskReg& preg, const AscendC::Reg::AddrReg& addrReg)
{
    if constexpr (IsSameType<T, float>::value) {
        StoreAlign<T, AscendC::Reg::StoreDist::DIST_NORM>(dst, src, addrReg, preg);
    } else {
        AscendC::Reg::RegTensor<T> xFp16;
        Cast<T, float, castTraitFp32ToFp16>(xFp16, src, preg);
        StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst, xFp16, addrReg, preg);
    }
}

// ---------------------------------------------------------------------------
// AR FullLoad（SoftmaxGradAR<T>）：NormComputeSmallR / NormCompute / NormComputePost
// ---------------------------------------------------------------------------

template <typename T>
__simd_vf__ inline void ArFullLoadNormComputeSmallR1VF(__ubuf__ T* dst, __ubuf__ T* x0, __ubuf__ T* x1,
                                                       uint16_t loopTimes, uint32_t rAligned, uint32_t rSize)
{
    uint32_t count = static_cast<uint32_t>(rSize);
    AscendC::Reg::RegTensor<float> reg0, reg1, reg2;
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg maskOri;
    for (uint16_t i = 0; i < loopTimes; i++) {
        AscendC::Reg::AddrReg arx0 = AscendC::Reg::CreateAddrReg<T>(i, rAligned);
        LoadTensorForDtypeTIn(x0, reg0, pMask, arx0);
        AscendC::Reg::AddrReg arx1 = AscendC::Reg::CreateAddrReg<T>(i, rAligned);
        LoadTensorForDtypeTIn(x1, reg1, pMask, arx1);
        Mul(reg2, reg0, reg1, pMask);

        Reduce<AscendC::Reg::ReduceType::SUM>(reg2, reg2, pMask);
        Duplicate(reg2, reg2, pFull);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        Mul(reg1, reg0, reg1, pMask);
        FusedMulSubDst(reg1, reg0, reg2, pMask);
#else
        Mul(reg1, reg0, reg1, pMask);
        Neg(reg0, reg0, pMask);
        MulAddDst(reg1, reg0, reg2, pMask);
#endif

        AscendC::Reg::AddrReg ardst = AscendC::Reg::CreateAddrReg<float>(i, rAligned);
        StoreTensorForDtypeTOut(dst, reg1, pMask, ardst);
    }
}

template <typename T>
__simd_vf__ inline void ArFullLoadNormComputeSmallR2VF(__ubuf__ T* dst, __ubuf__ T* x0, __ubuf__ T* x1,
                                                       __ubuf__ T* x0_1, __ubuf__ T* x1_1, uint16_t loopTimes,
                                                       uint32_t rAligned, uint32_t rSize)
{
    uint32_t count = static_cast<uint32_t>(rSize - VL_FP32);
    AscendC::Reg::RegTensor<float> reg0, reg1, reg0_1, reg1_1, reg2, reg2_1;
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg maskOri;
    for (uint16_t i = 0; i < loopTimes; i++) {
        AscendC::Reg::AddrReg arx0 = AscendC::Reg::CreateAddrReg<T>(i, rAligned);
        LoadTensorForDtypeTIn(x0, reg0, pFull, arx0);
        AscendC::Reg::AddrReg arx1 = AscendC::Reg::CreateAddrReg<T>(i, rAligned);
        LoadTensorForDtypeTIn(x1, reg1, pFull, arx1);
        AscendC::Reg::AddrReg arx0_1 = AscendC::Reg::CreateAddrReg<T>(i, rAligned);
        LoadTensorForDtypeTIn(x0_1, reg0_1, pMask, arx0_1);
        AscendC::Reg::AddrReg arx1_1 = AscendC::Reg::CreateAddrReg<T>(i, rAligned);
        LoadTensorForDtypeTIn(x1_1, reg1_1, pMask, arx1_1);

        Mul(reg2, reg0, reg1, pFull);
        Mul(reg2_1, reg0_1, reg1_1, pMask);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        // On the target arch, Add<MERGING> fuses Add<ZEROING>(reg2_1=reg2+reg2_1) + Copy<MERGING>(reg2=reg2_1)
        Add<float, AscendC::Reg::MaskMergeMode::MERGING>(reg2, reg2, reg2_1, pMask);
#else
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(reg2_1, reg2, reg2_1, pMask);
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(reg2, reg2_1, pMask);
#endif
        Reduce<AscendC::Reg::ReduceType::SUM>(reg2, reg2, pFull);
        Duplicate(reg2, reg2, pFull);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        Mul(reg1, reg0, reg1, pFull);
        FusedMulSubDst(reg1, reg0, reg2, pFull);
        AscendC::Reg::AddrReg ardst = AscendC::Reg::CreateAddrReg<float>(i, rAligned);
        StoreTensorForDtypeTOut(dst, reg1, pFull, ardst);

        Mul(reg1_1, reg0_1, reg1_1, pMask);
        FusedMulSubDst(reg1_1, reg0_1, reg2, pMask);
        AscendC::Reg::AddrReg ardst2 = AscendC::Reg::CreateAddrReg<float>(i, rAligned);
        StoreTensorForDtypeTOut(dst + VL_FP32, reg1_1, pMask, ardst2);
#else
        Mul(reg1, reg0, reg1, pFull);
        Neg(reg0, reg0, pFull);
        MulAddDst(reg1, reg0, reg2, pFull);
        AscendC::Reg::AddrReg ardst = AscendC::Reg::CreateAddrReg<float>(i, rAligned);
        StoreTensorForDtypeTOut(dst, reg1, pFull, ardst);

        Mul(reg1_1, reg0_1, reg1_1, pMask);
        Neg(reg0_1, reg0_1, pMask);
        MulAddDst(reg1_1, reg0_1, reg2, pMask);
        AscendC::Reg::AddrReg ardst2 = AscendC::Reg::CreateAddrReg<float>(i, rAligned);
        StoreTensorForDtypeTOut(dst + VL_FP32, reg1_1, pMask, ardst2);
#endif
    }
}

// NormCompute 块参数（11 个指针 + 8 个标量）由宿主按 tile 布局计算后逐个平铺传入，
// 符合 asc_vf_call「仅支持裸指针与基本数据类型」的约束。
template <typename T>
__simd_vf__ inline void ArFullLoadNormComputeVF(__ubuf__ float* sumBase, __ubuf__ T* foldSrcX0A, __ubuf__ T* foldSrcX0B,
                                                __ubuf__ T* tailSrcX0A, __ubuf__ T* tailSrcX0B, __ubuf__ T* unFoldX0,
                                                __ubuf__ T* foldSrcX1A, __ubuf__ T* foldSrcX1B, __ubuf__ T* tailSrcX1A,
                                                __ubuf__ T* tailSrcX1B, __ubuf__ T* unFoldX1, uint16_t outerLoopTimes,
                                                uint16_t mainFoldLoopTimes, uint16_t tailFoldLoopTimes,
                                                uint16_t unFoldLoopTimes, uint32_t tailFoldElemCount,
                                                uint32_t outerLoopStride, uint32_t innerLoopStride,
                                                uint32_t outerLoopDstStride)
{
    __ubuf__ float* dst = sumBase;

    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::UnalignRegForStore UReg;

    for (uint16_t i = 0; i < outerLoopTimes; i++) {
        dst = sumBase + i * outerLoopDstStride;
        for (uint16_t j = 0; j < mainFoldLoopTimes; j++) {
            AscendC::Reg::RegTensor<float> reg0, reg1, reg0_1, reg1_1, reg2, reg2_1;
            AscendC::Reg::AddrReg arfoldSrcX0A2d = AscendC::Reg::CreateAddrReg<T>(i, outerLoopStride, j,
                                                                                  innerLoopStride);
            LoadTensorForDtypeTIn(foldSrcX0A, reg0, pFull, arfoldSrcX0A2d);
            AscendC::Reg::AddrReg arfoldSrcX0B2d = AscendC::Reg::CreateAddrReg<T>(i, outerLoopStride, j,
                                                                                  innerLoopStride);
            LoadTensorForDtypeTIn(foldSrcX0B, reg1, pFull, arfoldSrcX0B2d);

            AscendC::Reg::AddrReg arfoldSrcX1A2d = AscendC::Reg::CreateAddrReg<T>(i, outerLoopStride, j,
                                                                                  innerLoopStride);
            LoadTensorForDtypeTIn(foldSrcX1A, reg0_1, pFull, arfoldSrcX1A2d);
            AscendC::Reg::AddrReg arfoldSrcX1B2d = AscendC::Reg::CreateAddrReg<T>(i, outerLoopStride, j,
                                                                                  innerLoopStride);
            LoadTensorForDtypeTIn(foldSrcX1B, reg1_1, pFull, arfoldSrcX1B2d);

            Mul(reg2, reg0, reg0_1, pFull);
            Mul(reg2_1, reg1, reg1_1, pFull);

            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(reg2, reg2, reg2_1, pFull);
            Reduce<AscendC::Reg::ReduceType::SUM>(reg2, reg2, pFull);
            AscendC::Reg::StoreUnAlign((__ubuf__ float*&)dst, reg2, UReg, 1);
        }
        for (uint16_t j = 0; j < tailFoldLoopTimes; j++) {
            uint32_t count = static_cast<uint32_t>(tailFoldElemCount);
            AscendC::Reg::RegTensor<float> reg0, reg1, reg2, reg0_1, reg1_1, reg2_1;
            AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);

            AscendC::Reg::AddrReg artailSrcX0A2d = AscendC::Reg::CreateAddrReg<T>(i, outerLoopStride, j,
                                                                                  innerLoopStride);
            LoadTensorForDtypeTIn(tailSrcX0A, reg0, pFull, artailSrcX0A2d);
            AscendC::Reg::AddrReg artailSrcX0B2d = AscendC::Reg::CreateAddrReg<T>(i, outerLoopStride, j,
                                                                                  innerLoopStride);
            LoadTensorForDtypeTIn(tailSrcX0B, reg1, pMask, artailSrcX0B2d);

            AscendC::Reg::AddrReg artailSrcX1A2d = AscendC::Reg::CreateAddrReg<T>(i, outerLoopStride, j,
                                                                                  innerLoopStride);
            LoadTensorForDtypeTIn(tailSrcX1A, reg0_1, pFull, artailSrcX1A2d);
            AscendC::Reg::AddrReg artailSrcX1B2d = AscendC::Reg::CreateAddrReg<T>(i, outerLoopStride, j,
                                                                                  innerLoopStride);
            LoadTensorForDtypeTIn(tailSrcX1B, reg1_1, pMask, artailSrcX1B2d);

            Mul(reg2, reg0, reg0_1, pFull);
            Mul(reg2_1, reg1, reg1_1, pMask);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            Add<float, AscendC::Reg::MaskMergeMode::MERGING>(reg2, reg2, reg2_1, pMask);
#else
            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(reg2_1, reg2, reg2_1, pMask);
            Move<float, AscendC::Reg::MaskMergeMode::MERGING>(reg2, reg2_1, pMask);
#endif
            Reduce<AscendC::Reg::ReduceType::SUM>(reg2, reg2, pFull);
            AscendC::Reg::StoreUnAlign((__ubuf__ float*&)dst, reg2, UReg, 1);
        }
        for (uint16_t j = 0; j < unFoldLoopTimes; j++) {
            AscendC::Reg::RegTensor<float> reg0, reg1, reg0_1;
            AscendC::Reg::AddrReg arunFoldX02d = AscendC::Reg::CreateAddrReg<T>(i, outerLoopStride, j, innerLoopStride);
            LoadTensorForDtypeTIn(unFoldX0, reg0, pFull, arunFoldX02d);
            AscendC::Reg::AddrReg arunFoldX12d = AscendC::Reg::CreateAddrReg<T>(i, outerLoopStride, j, innerLoopStride);
            LoadTensorForDtypeTIn(unFoldX1, reg0_1, pFull, arunFoldX12d);

            Mul(reg1, reg0, reg0_1, pFull);
            Reduce<AscendC::Reg::ReduceType::SUM>(reg1, reg1, pFull);
            AscendC::Reg::StoreUnAlign((__ubuf__ float*&)dst, reg1, UReg, 1);
        }
        AscendC::Reg::StoreUnAlignPost((__ubuf__ float*&)dst, UReg, 0);
    }
}

// 块外宿主局部 rLoopCount/oriR/oriRAligned（源自类成员 tl_）经参数传入
template <typename T>
__simd_vf__ inline void ArFullLoadNormComputePost1VF(__ubuf__ T* dst, __ubuf__ T* x0, __ubuf__ T* x1,
                                                     __ubuf__ float* sumTmp, uint16_t loopTimes, int64_t stride,
                                                     int64_t rSize, uint16_t rLoopCount, uint16_t oriR,
                                                     uint16_t oriRAligned)
{
    uint32_t count = static_cast<uint32_t>(rSize);
    AscendC::Reg::RegTensor<float> reg0, reg1, reg2;
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg maskOri;
    for (uint16_t i = 0; i < loopTimes; i++) {
        LoadAlign(reg0, (__ubuf__ float*)sumTmp + i * static_cast<uint32_t>(stride));
        Reduce<AscendC::Reg::ReduceType::SUM>(reg1, reg0, pMask);
        Duplicate(reg2, reg1, pFull);

        uint32_t sreg0 = static_cast<uint32_t>(oriR);
        for (uint16_t j = 0; j < rLoopCount; j++) {
            maskOri = AscendC::Reg::UpdateMask<float>(sreg0);
            uint32_t offset = j * VL_FP32 + i * oriRAligned;
            LoadTensorForDtypeTIn(x0, reg0, maskOri, offset);
            LoadTensorForDtypeTIn(x1, reg1, maskOri, offset);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            Mul(reg1, reg0, reg1, maskOri);
            FusedMulSubDst(reg1, reg0, reg2, maskOri);
#else
            Mul(reg1, reg0, reg1, maskOri);
            Neg(reg0, reg0, maskOri);
            MulAddDst(reg1, reg0, reg2, maskOri);
#endif
            StoreTensorForDtypeTOut(dst, reg1, maskOri, offset);
        }
    }
}

// 块外宿主局部 rLoopCount/oriR/oriRAligned（源自类成员 tl_）经参数传入
template <typename T>
__simd_vf__ inline void ArFullLoadNormComputePost2VF(__ubuf__ T* dst, __ubuf__ T* x0, __ubuf__ T* x1,
                                                     __ubuf__ float* sumTmpA, __ubuf__ float* sumTmpB,
                                                     uint16_t loopTimes, int64_t stride, int64_t rSize,
                                                     uint16_t rLoopCount, uint16_t oriR, uint16_t oriRAligned)
{
    uint32_t count = static_cast<uint32_t>(rSize - VL_FP32);
    AscendC::Reg::RegTensor<float> reg0, reg1, reg2;
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg maskOri;
    for (uint16_t i = 0; i < loopTimes; i++) {
        LoadAlign(reg0, (__ubuf__ float*)sumTmpA + i * static_cast<uint32_t>(stride));
        LoadAlign(reg1, (__ubuf__ float*)sumTmpB + i * static_cast<uint32_t>(stride));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        Add<float, AscendC::Reg::MaskMergeMode::MERGING>(reg0, reg0, reg1, pMask);
#else
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(reg1, reg0, reg1, pMask);
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(reg0, reg1, pMask);
#endif
        Reduce<AscendC::Reg::ReduceType::SUM>(reg2, reg0, pFull);
        Duplicate(reg2, reg2, pFull);
        uint32_t sreg0 = static_cast<uint32_t>(oriR);
        for (uint16_t j = 0; j < rLoopCount; j++) {
            maskOri = AscendC::Reg::UpdateMask<float>(sreg0);
            uint32_t offset = j * VL_FP32 + i * oriRAligned;

            LoadTensorForDtypeTIn(x0, reg0, maskOri, offset);
            LoadTensorForDtypeTIn(x1, reg1, maskOri, offset);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            Mul(reg1, reg0, reg1, maskOri);
            FusedMulSubDst(reg1, reg0, reg2, maskOri);
#else
            Mul(reg1, reg0, reg1, maskOri);
            Neg(reg0, reg0, maskOri);
            MulAddDst(reg1, reg0, reg2, maskOri);
#endif
            StoreTensorForDtypeTOut(dst, reg1, maskOri, offset);
        }
    }
}

// ---------------------------------------------------------------------------
// ArRecompute（SoftmaxGradArRecompute<T>）：MainBlockVF / FoldBlockVF / CalcOutVF
// ---------------------------------------------------------------------------

// 块内 CeilDivision 为 __aicore__ 宿主函数，展开为等价算术
template <typename T>
__simd_vf__ inline void ArRecomputeMainBlockComputeVF(__ubuf__ float* dst, __ubuf__ T* x0Local, __ubuf__ T* x1Local,
                                                      uint32_t ubFactor)
{
    AscendC::Reg::RegTensor<float> reg0, reg1;
    AscendC::Reg::MaskReg pregMask;

    uint32_t sreg = ubFactor;
    uint16_t loopNum = (ubFactor + VL_FP32 - 1) / VL_FP32; // CeilDivision(ubFactor, VL_FP32) 等价展开
    for (uint16_t j = 0; j < loopNum; j++) {
        pregMask = AscendC::Reg::UpdateMask<float>(sreg);
        uint32_t offset = j * VL_FP32;
        LoadTensorForDtypeT(x0Local, reg0, pregMask, offset);
        LoadTensorForDtypeT(x1Local, reg1, pregMask, offset);

        Mul(reg0, reg0, reg1, pregMask);

        AscendC::Reg::StoreAlign(dst + offset, reg0, pregMask);
    }
}

// 块内 CeilDivision 为 __aicore__ 宿主函数，展开为等价算术
template <typename T>
__simd_vf__ inline void ArRecomputeFoldBlockComputeVF(__ubuf__ float* dst, __ubuf__ T* x0Local, __ubuf__ T* x1Local,
                                                      uint32_t ubFactor)
{
    AscendC::Reg::RegTensor<float> reg0, reg1;
    AscendC::Reg::MaskReg pregMask;
    AscendC::Reg::MaskReg maskFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();

    uint16_t loopTimes = (ubFactor + VL_FP32 - 1) / VL_FP32; // CeilDivision(ubFactor, VL_FP32) 等价展开
    uint32_t sreg = ubFactor;
    for (uint16_t j = 0; j < loopTimes; j++) {
        pregMask = AscendC::Reg::UpdateMask<float>(sreg);
        uint32_t offset = j * VL_FP32;

        LoadTensorForDtypeT(x0Local, reg0, pregMask, offset);
        LoadTensorForDtypeT(x1Local, reg1, pregMask, offset);

        Mul(reg1, reg0, reg1, pregMask);

        AscendC::Reg::LoadAlign(reg0, dst + offset);

        AscendC::Reg::Add(reg1, reg0, reg1, pregMask);
        AscendC::Reg::Move<float, AscendC::Reg::MaskMergeMode::MERGING>(reg0, reg1, pregMask);

        AscendC::Reg::StoreAlign(dst + offset, reg0, maskFull);
    }
}

// 块内类成员 xSumTensor_ 由包装取值后经 xSumLocal 传入，
// 块内 CeilDivision 为 __aicore__ 宿主函数，展开为等价算术
template <typename T>
__simd_vf__ inline void ArRecomputeCalcOutComputeVF(__ubuf__ float* xSumLocal, __ubuf__ T* x0Local, __ubuf__ T* x1Local,
                                                    __ubuf__ T* yLocal, uint32_t ubFactor)
{
    AscendC::Reg::RegTensor<float> sumReg, x0Reg, x1Reg;
    AscendC::Reg::MaskReg pregMask;

    uint32_t sreg = ubFactor;
    uint16_t loopTimes = (ubFactor + VL_FP32 - 1) / VL_FP32; // CeilDivision(ubFactor, VL_FP32) 等价展开

    AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(sumReg, xSumLocal);

    for (uint16_t j = 0; j < loopTimes; j++) {
        pregMask = AscendC::Reg::UpdateMask<float>(sreg);
        uint32_t offset = j * VL_FP32;
        LoadTensorForDtypeT(x0Local, x0Reg, pregMask, offset);
        LoadTensorForDtypeT(x1Local, x1Reg, pregMask, offset);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        Mul(x1Reg, x0Reg, x1Reg, pregMask);
        FusedMulSubDst(x1Reg, x0Reg, sumReg, pregMask);
#else
        Mul(x1Reg, x0Reg, x1Reg, pregMask);
        Neg(x0Reg, x0Reg, pregMask);
        MulAddDst(x1Reg, x0Reg, sumReg, pregMask);
#endif
        StoreTensorForDtypeTOut(yLocal, x1Reg, pregMask, offset);
    }
}

// ---------------------------------------------------------------------------
// ARSmallR（SoftmaxGradARSmallR<T>）：CalcReduceSum / CalcOutput
// ---------------------------------------------------------------------------

// 块外宿主局部 tileA0Len/curTileRLenVl/loopA0Num（源自类成员 tilingData_）经参数传入
template <typename T>
__simd_vf__ inline void ArSmallRCalcReduceSumComputeVF(__ubuf__ float* tmpAddr, __ubuf__ float* tmpAddr2,
                                                       __ubuf__ T* x0Local, __ubuf__ T* x1Local, uint32_t tileA0Len,
                                                       uint16_t curTileRLenVl, uint16_t loopA0Num,
                                                       uint32_t curTileA0Len)
{
    RegTensor<float> x0Reg;
    RegTensor<float> x1Reg;

    MaskReg pregMask;
    uint32_t sreg = curTileA0Len;

    for (uint16_t k = 0; k < loopA0Num; k++) {
        pregMask = UpdateMask<float>(sreg);
        for (uint16_t i = 0; i < curTileRLenVl; i++) {
            uint32_t xOffset = i * tileA0Len + k * VL_FP32;
            LoadTensorForDtypeT(x0Local, x0Reg, pregMask, xOffset);
            LoadTensorForDtypeT(x1Local, x1Reg, pregMask, xOffset);

            Mul(x0Reg, x0Reg, x1Reg, pregMask);
            StoreAlign(tmpAddr + xOffset, x0Reg, pregMask);
            StoreAlign(tmpAddr2 + xOffset, x0Reg, pregMask);
        }
    }
}

// 块外宿主局部 tileA0Len/curTileRLenVl/loopA0Num（源自类成员 tilingData_）经参数传入，
// 类内 static constexpr xToFp32_ 等价展开为 IsSameType<T, float>::value
template <typename T>
__simd_vf__ inline void ArSmallRCalcOutputComputeVF(__ubuf__ float* xSumLocal, __ubuf__ float* tmpAddr2,
                                                    __ubuf__ T* tmpAddrTy, __ubuf__ T* x0Local, uint32_t tileA0Len,
                                                    uint16_t curTileRLenVl, uint16_t loopA0Num, uint32_t curTileA0Len)
{
    RegTensor<float> x0Reg;
    RegTensor<float> x1Reg;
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
            LoadTensorForDtypeT(x0Local, x0Reg, pregMask, xOffset);

            LoadAlign(x1Reg, tmpAddr2 + xOffset);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            FusedMulSubDst(x1Reg, x0Reg, sumReg, pregMask);
#else
            Neg(x0Reg, x0Reg, pregMask);
            MulAddDst(x1Reg, x0Reg, sumReg, pregMask);
#endif

            if constexpr (IsSameType<T, float>::value) {
                Reg::StoreAlign(tmpAddrTy + xOffset, x1Reg, pregMask);
            } else { // fp16、bf16
                RegTensor<T> xFp16;
                Reg::Cast<T, float, castTraitFp32ToFp16>(xFp16, x1Reg, pregMask);
                Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(tmpAddrTy + xOffset, xFp16, pregMask);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ARA FullLoad（SoftmaxGradARA<T>）：CalcReduceSum / CalcOutput
// ---------------------------------------------------------------------------

// 块外宿主局部 tileA0Len/curTileRLenVl/loopA0Num（源自类成员 tilingData_）经参数传入
template <typename T>
__simd_vf__ inline void AraCalcReduceSumVF(__ubuf__ float* yLocal, __ubuf__ T* x0Local, __ubuf__ T* x1Local,
                                           uint32_t tileA0Len, uint16_t curTileRLenVl, uint16_t loopA0Num,
                                           uint32_t curTileA0Len)
{
    RegTensor<float> x0Reg;
    RegTensor<float> x1Reg;

    MaskReg pregMask;
    uint32_t sreg = curTileA0Len;

    for (uint16_t k = 0; k < loopA0Num; k++) {
        pregMask = UpdateMask<float>(sreg);
        for (uint16_t i = 0; i < curTileRLenVl; i++) {
            uint32_t xOffset = i * tileA0Len + k * VL_FP32;
            LoadTensorForDtypeT(x0Local, x0Reg, pregMask, xOffset);
            LoadTensorForDtypeT(x1Local, x1Reg, pregMask, xOffset);

            Mul(x0Reg, x0Reg, x1Reg, pregMask);
            StoreAlign(((__ubuf__ float*)yLocal) + xOffset, x0Reg, pregMask);
        }
    }
}

// 块外宿主局部 tileA0Len/curTileRLenVl/loopA0Num（源自类成员 tilingData_）经参数传入
template <typename T>
__simd_vf__ inline void AraCalcOutputVF(__ubuf__ T* yLocal, __ubuf__ float* xSumLocal, __ubuf__ T* x0Local,
                                        __ubuf__ T* x1Local, uint32_t tileA0Len, uint16_t curTileRLenVl,
                                        uint16_t loopA0Num, uint32_t curTileA0Len)
{
    RegTensor<float> x0Reg;
    RegTensor<float> x1Reg;
    RegTensor<float> sumReg;

    MaskReg pregMask;
    uint32_t sreg = curTileA0Len;

    for (uint16_t k = 0; k < loopA0Num; k++) {
        pregMask = UpdateMask<float>(sreg);
        Reg::AddrReg arxSumLocalBrc = Reg::CreateAddrReg<float>(k, VL_FP32);
        LoadAlign<float, LoadDist::DIST_NORM>(sumReg, (__ubuf__ float*)xSumLocal, arxSumLocalBrc);
        for (uint16_t i = 0; i < curTileRLenVl; i++) {
            uint32_t xOffset = i * tileA0Len + k * VL_FP32;
            LoadTensorForDtypeT(x0Local, x0Reg, pregMask, xOffset);
            LoadTensorForDtypeT(x1Local, x1Reg, pregMask, xOffset);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            Mul(x1Reg, x0Reg, x1Reg, pregMask);
            FusedMulSubDst(x1Reg, x0Reg, sumReg, pregMask);
#else
            Mul(x1Reg, x0Reg, x1Reg, pregMask);
            Neg(x0Reg, x0Reg, pregMask);
            MulAddDst(x1Reg, x0Reg, sumReg, pregMask);
#endif

            if constexpr (IsSameType<T, float>::value) {
                StoreAlign(((__ubuf__ float*)yLocal) + xOffset, x1Reg, pregMask);
            } else { // fp16、bf16
                RegTensor<T> xFp16;
                Cast<T, float, castTraitFp32ToFp16>(xFp16, x1Reg, pregMask);
                StoreAlign<T, StoreDist::DIST_PACK_B32>(((__ubuf__ T*)yLocal) + xOffset, xFp16, pregMask);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ARA Recompute（SoftmaxGradARARecompute<T>）：ProcessMainBlock / ProcessFoldBlock / CalcOutput
// ---------------------------------------------------------------------------

// 块外宿主局部 outerLoopSrcStride（源自类成员 tilingData_->tileA0Len）经参数传入
template <typename T>
__simd_vf__ inline void AraRecomputeMainBlockVF(__ubuf__ float* dst, __ubuf__ T* x0, __ubuf__ T* x1, uint16_t loopA0Num,
                                                uint16_t outerLoopTimes, uint32_t outerLoopSrcStride,
                                                int64_t curTileA0Len)
{
    MaskReg pregMask;
    uint32_t sreg = curTileA0Len;

    RegTensor<float> x0Reg;
    RegTensor<float> x1Reg;

    for (uint16_t j = 0; j < loopA0Num; ++j) {
        pregMask = UpdateMask<float>(sreg);
        for (uint16_t i = 0; i < outerLoopTimes; ++i) {
            uint32_t xOffset = i * outerLoopSrcStride + j * VL_FP32;
            LoadTensorForDtypeT(x0, x0Reg, pregMask, xOffset);
            LoadTensorForDtypeT(x1, x1Reg, pregMask, xOffset);
            Mul(x0Reg, x0Reg, x1Reg, pregMask);
            StoreAlign((__ubuf__ float*)dst + xOffset, x0Reg, pregMask);
        }
    }
}

// 块外宿主局部 outerLoopSrcStride（源自类成员 tilingData_->tileA0Len）经参数传入
template <typename T>
__simd_vf__ inline void AraRecomputeFoldBlockVF(__ubuf__ float* dst, __ubuf__ T* x0, __ubuf__ T* x1, uint16_t loopA0Num,
                                                uint16_t outerLoopTimes, uint32_t outerLoopSrcStride,
                                                int64_t curTileA0Len)
{
    MaskReg pregMask;
    uint32_t sreg = curTileA0Len;

    RegTensor<float> x0Reg;
    RegTensor<float> x1Reg;

    for (uint16_t j = 0; j < loopA0Num; ++j) {
        pregMask = UpdateMask<float>(sreg);
        for (uint16_t i = 0; i < outerLoopTimes; ++i) {
            uint32_t xOffset = i * outerLoopSrcStride + j * VL_FP32;
            LoadTensorForDtypeT(x0, x0Reg, pregMask, xOffset);
            LoadTensorForDtypeT(x1, x1Reg, pregMask, xOffset);
            Mul(x0Reg, x0Reg, x1Reg, pregMask);
            LoadAlign(x1Reg, (__ubuf__ float*)dst + xOffset);
            Add(x1Reg, x1Reg, x0Reg, pregMask);
            StoreAlign((__ubuf__ float*)dst + xOffset, x1Reg, pregMask);
        }
    }
}

// 块外宿主局部 tileA0Len/curTileRLenVl（源自类成员 tilingData_）经参数传入
template <typename T>
__simd_vf__ inline void AraRecomputeCalcOutputVF(__ubuf__ T* yLocal, __ubuf__ float* xSumLocal, __ubuf__ T* x0Local,
                                                 __ubuf__ T* x1Local, uint32_t tileA0Len, uint16_t curTileRLenVl,
                                                 uint16_t loopA0Num, uint32_t curTileA0Len)
{
    RegTensor<float> x0Reg;
    RegTensor<float> x1Reg;
    RegTensor<float> sumReg;

    MaskReg pregMask;
    uint32_t sreg = curTileA0Len;

    for (uint16_t k = 0; k < loopA0Num; k++) {
        pregMask = UpdateMask<float>(sreg);
        Reg::AddrReg arxSumLocalBrc = Reg::CreateAddrReg<float>(k, VL_FP32);
        LoadAlign<float, LoadDist::DIST_NORM>(sumReg, (__ubuf__ float*)xSumLocal, arxSumLocalBrc);
        for (uint16_t i = 0; i < curTileRLenVl; i++) {
            uint32_t xOffset = i * tileA0Len + k * VL_FP32;
            LoadTensorForDtypeT(x0Local, x0Reg, pregMask, xOffset);
            LoadTensorForDtypeT(x1Local, x1Reg, pregMask, xOffset);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            Mul(x1Reg, x0Reg, x1Reg, pregMask);
            FusedMulSubDst(x1Reg, x0Reg, sumReg, pregMask);
#else
            Mul(x1Reg, x0Reg, x1Reg, pregMask);
            Neg(x0Reg, x0Reg, pregMask);
            MulAddDst(x1Reg, x0Reg, sumReg, pregMask);
#endif

            // copy out
            if constexpr (IsSameType<T, float>::value) {
                StoreAlign(((__ubuf__ float*)yLocal) + xOffset, x1Reg, pregMask);
            } else { // fp16、bf16
                RegTensor<T> xFp16;
                Cast<T, float, castTraitFp32ToFp16>(xFp16, x1Reg, pregMask);
                StoreAlign<T, StoreDist::DIST_PACK_B32>(((__ubuf__ T*)yLocal) + xOffset, xFp16, pregMask);
            }
        }
    }
}

} // namespace SoftmaxGradOps

#endif // ASCENDC_SOFTMAX_GRAD_VF_H_
