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
 * \file confusion_softmax_grad_base.h
 * \brief
 */

#ifndef NORM_CONFUSION_SOFTMAX_GRAD_BASE_H
#define NORM_CONFUSION_SOFTMAX_GRAD_BASE_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "../inc/kernel_utils.h"

namespace ConfusionSoftmaxGradOps {
using namespace AscendC;
using AscendC::Reg::LoadAlign;

constexpr static AscendC::Reg::CastTrait castTraitFp16ToFp32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr static AscendC::Reg::CastTrait castTraitFp32ToFp16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr static int64_t CONST_ZERO = 0;
constexpr static int64_t CONST_ONE = 1;
constexpr static int64_t CONST_TWO = 2;
constexpr static int64_t CONST_THREE = 3;
constexpr static int64_t CONST_FOUR = 4;
constexpr static int64_t CONST_FIVE = 5;
constexpr static int64_t CONST_SIX = 6;
constexpr static int64_t CONST_SEVEN = 7;
constexpr static int64_t CONST_EIGHT = 8;
constexpr static int64_t CONST_SIXTY_THREE = 63;
constexpr static uint32_t VL_FP32 = static_cast<int64_t>(Ops::Base::GetVRegSize()) / sizeof(float);

class ConfusionSoftmaxGradOpsBase {
public:
    __aicore__ inline ConfusionSoftmaxGradOpsBase() : pipe_(nullptr){};

protected:
    __aicore__ inline static int64_t FindNearestPower2(const int64_t value);
    __aicore__ inline static int64_t GetCacheID(const int64_t idx);

protected:
    __aicore__ inline static void UpdateCache(const LocalTensor<float>& dstTensor, const LocalTensor<float>& srcTensor,
                                              const int64_t cacheID, const int64_t stride, const int64_t count);
    __aicore__ inline static void Normalize(const LocalTensor<float>& dstTensor, const LocalTensor<float>& srcTensor,
                                            const LocalTensor<float>& meanTensor, const LocalTensor<float>& rstdTensor,
                                            const int64_t rowSize, const int64_t colSize);

protected:
    TPipe* pipe_;
}; // class ConfusionSoftmaxGradOpsBase

// IMPL
__aicore__ inline int64_t ConfusionSoftmaxGradOpsBase::FindNearestPower2(const int64_t value)
{
    if (value <= CONST_ONE) {
        return CONST_ZERO;
    } else if (value <= CONST_TWO) {
        return CONST_ONE;
    } else if (value <= CONST_FOUR) {
        return CONST_TWO;
    } else {
        const int64_t num = value - CONST_ONE;
        const int64_t pow = CONST_SIXTY_THREE - AscendC::ScalarCountLeadingZero(num);
        return (CONST_ONE << pow);
    }
}

__aicore__ inline int64_t ConfusionSoftmaxGradOpsBase::GetCacheID(const int64_t idx)
{
    return AscendC::ScalarGetCountOfValue<1>(idx ^ (idx + CONST_ONE)) - CONST_ONE;
}

template <uint32_t RSize, int32_t TailCount = -1, int32_t Index = 0, int32_t Depth = 1>
struct NlastDichotomyAdd {
    __aicore__ static inline void LoadAndAccumulate(AscendC::Reg::RegTensor<float>& acc, __ubuf__ float*& srcA,
                                                    __ubuf__ float*& srcB, AscendC::Reg::MaskReg& pMask,
                                                    uint32_t stride)
    {
        AscendC::Reg::RegTensor<float> aReg, bReg;
        __ubuf__ float* srcAOffset = srcA + stride * CONST_TWO;
        __ubuf__ float* srcBOffset = srcB + stride * CONST_TWO;
        if constexpr (TailCount <= 0) {
            NlastDichotomyAdd<(RSize + 1) / CONST_TWO>::LoadAndAccumulate(aReg, srcA, srcAOffset, pMask,
                                                                          stride * CONST_TWO);
            NlastDichotomyAdd<RSize / CONST_TWO>::LoadAndAccumulate(bReg, srcB, srcBOffset, pMask, stride * CONST_TWO);
        }
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(acc, aReg, bReg, pMask);
    }
    __aicore__ static inline void LoadAndAccumulate(AscendC::Reg::RegTensor<float>& acc, __ubuf__ float*& srcA,
                                                    __ubuf__ float*& srcB, AscendC::Reg::MaskReg& pMask,
                                                    uint32_t stride, uint32_t offset)
    {
        AscendC::Reg::RegTensor<float> aReg, bReg;
        __ubuf__ float* srcAOffset = srcA + stride * CONST_TWO;
        __ubuf__ float* srcBOffset = srcB + stride * CONST_TWO;
        if constexpr (TailCount <= 0) {
            NlastDichotomyAdd<(RSize + 1) / CONST_TWO>::LoadAndAccumulate(aReg, srcA, srcAOffset, pMask,
                                                                          stride * CONST_TWO, offset);
            NlastDichotomyAdd<RSize / CONST_TWO>::LoadAndAccumulate(bReg, srcB, srcBOffset, pMask, stride * CONST_TWO,
                                                                    offset);
        } else {
            NlastDichotomyAdd<(RSize + 1) / CONST_TWO, TailCount, Index, Depth * CONST_TWO>::LoadAndAccumulate(
                aReg, srcA, srcAOffset, pMask, stride * CONST_TWO, offset);
            NlastDichotomyAdd<RSize / CONST_TWO, TailCount, Index + Depth, Depth * CONST_TWO>::LoadAndAccumulate(
                bReg, srcB, srcBOffset, pMask, stride * CONST_TWO, offset);
        }
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(acc, aReg, bReg, pMask);
    }
};

template <int32_t TailCount, int32_t Index, int32_t Depth>
struct NlastDichotomyAdd<CONST_TWO, TailCount, Index, Depth> {
    __aicore__ static inline void LoadAndAccumulate(AscendC::Reg::RegTensor<float>& acc, __ubuf__ float*& srcA,
                                                    __ubuf__ float*& srcB, AscendC::Reg::MaskReg& pMask,
                                                    uint32_t stride)
    {
        AscendC::Reg::RegTensor<float> aReg, bReg;
        LoadAlign(aReg, (__ubuf__ float*)srcA);
        LoadAlign(bReg, (__ubuf__ float*)srcB);
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(acc, aReg, bReg, pMask);
    }
    __aicore__ static inline void LoadAndAccumulate(AscendC::Reg::RegTensor<float>& acc, __ubuf__ float*& srcA,
                                                    __ubuf__ float*& srcB, AscendC::Reg::MaskReg& pMask,
                                                    uint32_t stride, uint32_t offset)
    {
        if constexpr (TailCount <= 0) {
            AscendC::Reg::RegTensor<float> aReg, bReg, cReg;
            LoadAlign(aReg, (__ubuf__ float*)srcA);
            LoadAlign(bReg, (__ubuf__ float*)srcA + offset);
            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
            LoadAlign(bReg, (__ubuf__ float*)srcB);
            LoadAlign(cReg, (__ubuf__ float*)srcB + offset);
            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(bReg, bReg, cReg, pMask);
            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(acc, aReg, bReg, pMask);
        } else {
            if constexpr (Index + Depth < TailCount) {
                AscendC::Reg::RegTensor<float> aReg, bReg, cReg;
                LoadAlign(aReg, (__ubuf__ float*)srcA);
                LoadAlign(bReg, (__ubuf__ float*)srcA + offset);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
                LoadAlign(bReg, (__ubuf__ float*)srcB);
                LoadAlign(cReg, (__ubuf__ float*)srcB + offset);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(bReg, bReg, cReg, pMask);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(acc, aReg, bReg, pMask);
            } else if constexpr (Index < TailCount) {
                AscendC::Reg::RegTensor<float> aReg, bReg;
                LoadAlign(aReg, (__ubuf__ float*)srcA);
                LoadAlign(bReg, (__ubuf__ float*)srcA + offset);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
                LoadAlign(bReg, (__ubuf__ float*)srcB);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(acc, aReg, bReg, pMask);
            } else {
                AscendC::Reg::RegTensor<float> aReg, bReg;
                LoadAlign(aReg, (__ubuf__ float*)srcA);
                LoadAlign(bReg, (__ubuf__ float*)srcB);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(acc, aReg, bReg, pMask);
            }
        }
    }
};

template <>
struct NlastDichotomyAdd<CONST_TWO> {
    __aicore__ static inline void LoadAndAccumulate(AscendC::Reg::RegTensor<float>& acc, __ubuf__ float*& srcA,
                                                    __ubuf__ float*& srcB, AscendC::Reg::MaskReg& pMask,
                                                    uint32_t stride)
    {
        AscendC::Reg::RegTensor<float> aReg, bReg;
        LoadAlign(aReg, (__ubuf__ float*)srcA);
        LoadAlign(bReg, (__ubuf__ float*)srcB);
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(acc, aReg, bReg, pMask);
    }
    __aicore__ static inline void LoadAndAccumulate(AscendC::Reg::RegTensor<float>& acc, __ubuf__ float*& srcA,
                                                    __ubuf__ float*& srcB, AscendC::Reg::MaskReg& pMask,
                                                    uint32_t stride, uint32_t offset)
    {
        AscendC::Reg::RegTensor<float> aReg, bReg, cReg;
        LoadAlign(aReg, (__ubuf__ float*)srcA);
        LoadAlign(bReg, (__ubuf__ float*)srcA + offset);
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
        LoadAlign(bReg, (__ubuf__ float*)srcB);
        LoadAlign(cReg, (__ubuf__ float*)srcB + offset);
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(bReg, bReg, cReg, pMask);
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(acc, aReg, bReg, pMask);
    }
};

template <>
struct NlastDichotomyAdd<1> {
    __aicore__ static inline void LoadAndAccumulate(AscendC::Reg::RegTensor<float>& acc, __ubuf__ float*& srcA,
                                                    __ubuf__ float*& srcB, AscendC::Reg::MaskReg& pMask,
                                                    uint32_t stride)
    {
        LoadAlign(acc, (__ubuf__ float*)srcA);
    }
};

__simd_vf__ inline void UpdateCacheVF(__ubuf__ float* dstAddr, __ubuf__ float* cahAddr, __ubuf__ float* srcAddr,
                                      uint16_t outerLoopTimes, uint16_t innerLoopTimes, uint32_t outerLoopStride,
                                      uint32_t innerLoopStride, int64_t count)
{
    uint32_t sreg = static_cast<uint32_t>(count);
    AscendC::Reg::RegTensor<float> aReg, bReg;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        pMask = AscendC::Reg::UpdateMask<float>(sreg);
        // src/cah 一维 i 步进(共用); dst 二维 i/j 步进
        AscendC::Reg::AddrReg srcRegAddr = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride);
        LoadAlign(aReg, srcAddr, srcRegAddr);
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            AscendC::Reg::AddrReg dstRegAddr = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride, j,
                                                                                  innerLoopStride);
            LoadAlign(bReg, dstAddr, dstRegAddr);
            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
        }
        StoreAlign(cahAddr, aReg, srcRegAddr, pMask);
    }
}

__aicore__ inline void ConfusionSoftmaxGradOpsBase::UpdateCache(const LocalTensor<float>& dstTensor,
                                                                const LocalTensor<float>& srcTensor,
                                                                const int64_t cacheID, const int64_t stride,
                                                                const int64_t count)
{
    // UpdateCache
    uint16_t outerLoopTimes = ops::CeilDiv(static_cast<int64_t>(count * sizeof(float)),
                                           static_cast<int64_t>(Ops::Base::GetVRegSize()));
    uint16_t innerLoopTimes = cacheID;
    uint32_t outerLoopStride = VL_FP32;
    uint32_t innerLoopStride = stride;
    __ubuf__ float* dstAddr = (__ubuf__ float*)dstTensor.GetPhyAddr();
    __ubuf__ float* cahAddr = (__ubuf__ float*)dstTensor.GetPhyAddr() + cacheID * stride;
    __ubuf__ float* srcAddr = (__ubuf__ float*)srcTensor.GetPhyAddr();
    asc_vf_call<UpdateCacheVF>(dstAddr, cahAddr, srcAddr, outerLoopTimes, innerLoopTimes, outerLoopStride,
                               innerLoopStride, count);
}

__simd_vf__ inline void NormalizeVF(__ubuf__ float* dstAddr, __ubuf__ float* srcAddr, __ubuf__ float* meanAddr,
                                    __ubuf__ float* rstdAddr, uint16_t outerLoopTimes, uint16_t innerLoopTimes,
                                    uint32_t outerLoopStride, uint32_t innerLoopStride, int64_t colSize)
{
    uint32_t count;
    AscendC::Reg::RegTensor<float> aReg, bReg, cReg;
    AscendC::Reg::RegTensor<float> meanReg, rstdReg;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        count = static_cast<uint32_t>(colSize);
        // mean/rstd 每行一个标量广播, 一维地址寄存器按元素 i 步进
        AscendC::Reg::AddrReg meanRegAddr = AscendC::Reg::CreateAddrReg<float>(i, 1);
        AscendC::Reg::AddrReg rstdRegAddr = AscendC::Reg::CreateAddrReg<float>(i, 1);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(meanReg, meanAddr, meanRegAddr);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr, rstdRegAddr);
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            pMask = AscendC::Reg::UpdateMask<float>(count);
            AscendC::Reg::AddrReg srcRegAddr = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride, j,
                                                                                  innerLoopStride);
            AscendC::Reg::AddrReg dstRegAddr = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride, j,
                                                                                  innerLoopStride);
            LoadAlign(aReg, srcAddr, srcRegAddr);
            Sub<float, AscendC::Reg::MaskMergeMode::ZEROING>(bReg, aReg, meanReg, pMask);
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, bReg, rstdReg, pMask);
            StoreAlign(dstAddr, cReg, dstRegAddr, pMask);
        }
    }
}

__aicore__ inline void ConfusionSoftmaxGradOpsBase::Normalize(const LocalTensor<float>& dstTensor,
                                                              const LocalTensor<float>& srcTensor,
                                                              const LocalTensor<float>& meanTensor,
                                                              const LocalTensor<float>& rstdTensor,
                                                              const int64_t rowSize, const int64_t colSize)
{
    // Normalize
    uint16_t outerLoopTimes = rowSize;
    uint16_t innerLoopTimes = ops::CeilDiv(static_cast<int64_t>(colSize * sizeof(float)),
                                           static_cast<int64_t>(Ops::Base::GetVRegSize()));
    uint32_t outerLoopStride = colSize;
    uint32_t innerLoopStride = VL_FP32;
    __ubuf__ float* dstAddr = (__ubuf__ float*)dstTensor.GetPhyAddr();
    __ubuf__ float* srcAddr = (__ubuf__ float*)srcTensor.GetPhyAddr();
    __ubuf__ float* meanAddr = (__ubuf__ float*)meanTensor.GetPhyAddr();
    __ubuf__ float* rstdAddr = (__ubuf__ float*)rstdTensor.GetPhyAddr();
    asc_vf_call<NormalizeVF>(dstAddr, srcAddr, meanAddr, rstdAddr, outerLoopTimes, innerLoopTimes, outerLoopStride,
                             innerLoopStride, colSize);
}
} // namespace ConfusionSoftmaxGradOps

namespace ConfusionSoftmaxGradOps {
using namespace AscendC;
using namespace AscendC::Reg;

// ---------------------------------------------------------------------------
// __simd_callee__ helpers：dtype 自适应 Load/Store，仅被本文件 VF 体内调用。
// ---------------------------------------------------------------------------

template <typename T>
__simd_callee__ inline void LoadTensorForDtypeT(__ubuf__ T* src, AscendC::Reg::RegTensor<float>& dst,
                                                AscendC::Reg::MaskReg& pregMask, uint32_t offset)
{
    if constexpr (IsSameType<T, float>::value) {
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(dst, (__ubuf__ float*)src + offset);
    } else { // fp16、bf16
        AscendC::Reg::RegTensor<T> xFp16;
        LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(xFp16, ((__ubuf__ T*)src + offset));
        Cast<float, T, castTraitFp16ToFp32>(dst, xFp16, pregMask);
    }
}

template <typename T>
__simd_callee__ inline void LoadTensorForDtypeTIn(__ubuf__ T* src, AscendC::Reg::RegTensor<float>& dst,
                                                  AscendC::Reg::MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, float>::value) {
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(dst, src + offset);
    } else {
        AscendC::Reg::RegTensor<T> xFp16;
        LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(xFp16, src + offset);
        Cast<float, T, castTraitFp16ToFp32>(dst, xFp16, preg);
    }
}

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
__simd_callee__ inline void LoadTensorForDtypeTIn(__ubuf__ T* src, AscendC::Reg::RegTensor<float>& dst,
                                                  AscendC::Reg::MaskReg& preg, const AscendC::Reg::AddrReg& addrReg)
{
    if constexpr (IsSameType<T, float>::value) {
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(dst, src, addrReg);
    } else {
        AscendC::Reg::RegTensor<T> xFp16;
        LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(xFp16, src, addrReg);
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
// ArRecompute：cast + mul 主块 / fold 累加块 / 输出块
// ---------------------------------------------------------------------------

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

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        AscendC::Reg::Add<float, AscendC::Reg::MaskMergeMode::MERGING>(reg0, reg0, reg1, pregMask);
#else
        AscendC::Reg::Add(reg1, reg0, reg1, pregMask);
        AscendC::Reg::Move<float, AscendC::Reg::MaskMergeMode::MERGING>(reg0, reg1, pregMask);
#endif

        AscendC::Reg::StoreAlign(dst + offset, reg0, maskFull);
    }
}

template <typename T>
__simd_vf__ inline void ArRecomputeCalcOutComputeVF(__ubuf__ float* xSumLocal, __ubuf__ T* x0Local, __ubuf__ T* yLocal,
                                                    uint32_t ubFactor)
{
    AscendC::Reg::RegTensor<float> sumReg, x0Reg;
    AscendC::Reg::MaskReg pregMask;

    uint32_t sreg = ubFactor;
    uint16_t loopTimes = (ubFactor + VL_FP32 - 1) / VL_FP32; // CeilDivision(ubFactor, VL_FP32) 等价展开

    AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(sumReg, xSumLocal);

    for (uint16_t j = 0; j < loopTimes; j++) {
        pregMask = AscendC::Reg::UpdateMask<float>(sreg);
        uint32_t offset = j * VL_FP32;
        LoadTensorForDtypeT(x0Local, x0Reg, pregMask, offset);
        Sub(x0Reg, x0Reg, sumReg, pregMask);
        StoreTensorForDtypeTOut(yLocal, x0Reg, pregMask, offset);
    }
}

// ---------------------------------------------------------------------------
// AR FullLoad：NormComputePostWithMul / NormCompute / NormComputePost
// ---------------------------------------------------------------------------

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
        AscendC::Reg::AddrReg arx0 = AscendC::Reg::CreateAddrReg<T>(i, stride);
        LoadTensorForDtypeTIn(x0, reg0, pMask, arx0);
        AscendC::Reg::AddrReg arx1 = AscendC::Reg::CreateAddrReg<T>(i, stride);
        LoadTensorForDtypeTIn(x1, reg1, pMask, arx1);
        AscendC::Reg::Mul(reg2, reg0, reg1, pMask);
        Reduce<AscendC::Reg::ReduceType::SUM>(reg2, reg2, pMask);
        Duplicate(reg2, reg2, pFull);
        AscendC::Reg::Sub(reg0, reg0, reg2, pMask);
        AscendC::Reg::AddrReg ardst = AscendC::Reg::CreateAddrReg<T>(i, stride);
        StoreTensorForDtypeTOut(dst, reg0, pMask, ardst);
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
        // x0/x1/dst 主块与 _1 尾块各一维 i 步进
        AscendC::Reg::AddrReg arx0 = AscendC::Reg::CreateAddrReg<T>(i, stride);
        LoadTensorForDtypeTIn(x0, reg0, pFull, arx0);
        AscendC::Reg::AddrReg arx0_1 = AscendC::Reg::CreateAddrReg<T>(i, stride);
        LoadTensorForDtypeTIn(x0_1, reg0_1, pMask, arx0_1);

        AscendC::Reg::AddrReg arx1 = AscendC::Reg::CreateAddrReg<T>(i, stride);
        LoadTensorForDtypeTIn(x1, reg1, pFull, arx1);
        AscendC::Reg::AddrReg arx1_1 = AscendC::Reg::CreateAddrReg<T>(i, stride);
        LoadTensorForDtypeTIn(x1_1, reg1_1, pMask, arx1_1);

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
        AscendC::Reg::AddrReg ardst = AscendC::Reg::CreateAddrReg<T>(i, stride);
        StoreTensorForDtypeTOut(dst, reg0, pFull, ardst);

        Sub(reg0_1, reg0_1, reg2, pMask);
        AscendC::Reg::AddrReg ardst2 = AscendC::Reg::CreateAddrReg<T>(i, stride);
        StoreTensorForDtypeTOut(dst + VL_FP32, reg0_1, pMask, ardst2);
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

    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        dst = sumBase + i * outerLoopDstStride;
        for (uint16_t j = 0; j < mainFoldLoopTimes; ++j) {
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
            AscendC::Reg::AddrReg arunFoldX02d = AscendC::Reg::CreateAddrReg<T>(i, outerLoopStride, j, innerLoopStride);
            LoadTensorForDtypeTIn(unFoldX0, reg0, pFull, arunFoldX02d);
            AscendC::Reg::AddrReg arunFoldX12d = AscendC::Reg::CreateAddrReg<T>(i, outerLoopStride, j, innerLoopStride);
            LoadTensorForDtypeTIn(unFoldX1, reg0_1, pFull, arunFoldX12d);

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
        AscendC::Reg::AddrReg arsumTmp = AscendC::Reg::CreateAddrReg<float>(i, stride);
        LoadAlign(reg0, (__ubuf__ float*)sumTmp, arsumTmp);
        Reduce<AscendC::Reg::ReduceType::SUM>(reg1, reg0, pMask);
        Duplicate(reg2, reg1, pFull);
        uint32_t sreg0 = static_cast<uint32_t>(oriR);
        for (uint16_t j = 0; j < rLoopCount; ++j) {
            maskOri = AscendC::Reg::UpdateMask<float>(sreg0);
            uint32_t addrPtr = j * VL_FP32 + i * oriRAligned;
            LoadTensorForDtypeTIn(x0, reg1, maskOri, addrPtr);
            AscendC::Reg::Sub(reg1, reg1, reg2, maskOri);
            StoreTensorForDtypeTOut(dst, reg1, maskOri, addrPtr);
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
            uint32_t addrPtr = j * VL_FP32 + i * oriRAligned;
            LoadTensorForDtypeTIn(x0, reg1, maskOri, addrPtr);
            AscendC::Reg::Sub(reg1, reg1, reg2, maskOri);
            StoreTensorForDtypeTOut(dst, reg1, maskOri, addrPtr);
        }
    }
}

// ---------------------------------------------------------------------------
// ARSmallR：CalcReduceSum / CalcOutput
// ---------------------------------------------------------------------------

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
            uint32_t xOffset = i * tileA0Len + k * VL_FP32;
            LoadTensorForDtypeT(x0Local, x0Reg, pregMask, xOffset);
            LoadTensorForDtypeT(x1Local, x1Reg, pregMask, xOffset);

            Mul(x0Reg, x0Reg, x1Reg, pregMask);
            StoreAlign(tmpAddr + xOffset, x0Reg, pregMask);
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
        // sum 每列一个, 一维地址寄存器按 VL_FP32 步进
        Reg::AddrReg sumRegAddr = Reg::CreateAddrReg<float>(k, VL_FP32);
        LoadAlign<float, LoadDist::DIST_NORM>(sumReg, (__ubuf__ float*)xSumLocal, sumRegAddr);
        for (uint16_t i = 0; i < curTileRLenVl; i++) {
            uint32_t xOffset = i * tileA0LenLocal + k * VL_FP32;
            LoadTensorForDtypeT(x0Local, x0Reg, pregMask, xOffset);

            Sub(x0Reg, x0Reg, sumReg, pregMask);

            if constexpr (IsSameType<T, float>::value) {
                Reg::StoreAlign(tmpAddrTy + xOffset, x0Reg, pregMask);
            } else { // fp16、bf16
                RegTensor<T> xFp16;
                Reg::Cast<T, float, castTraitFp32ToFp16>(xFp16, x0Reg, pregMask);
                Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(tmpAddrTy + xOffset, xFp16, pregMask);
            }
        }
    }
}

} // namespace ConfusionSoftmaxGradOps

#endif // NORM_CONFUSION_SOFTMAX_GRAD_BASE_H
