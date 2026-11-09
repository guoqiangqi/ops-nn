/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file log_softmax_grad_base.h
 * \brief
 */

#ifndef LOG_SOFTMAX_GRAD_BASE_H
#define LOG_SOFTMAX_GRAD_BASE_H

#include "kernel_tiling/kernel_tiling.h"
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#include "adv_api/reduce/reduce.h"
#else
#include "kernel_operator.h"
#endif
#include "op_kernel/platform_util.h"
#include "op_kernel/math_util.h"

namespace LogSoftmaxGradOps {
using namespace AscendC;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::Move;
using AscendC::Reg::Reduce;
using AscendC::Reg::StoreAlign;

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

class LogSoftmaxGradOpsBase {
public:
    __aicore__ inline LogSoftmaxGradOpsBase() : pipe_(nullptr){};

protected:
    __aicore__ inline static int64_t FindNearestPower2(const int64_t value);
    __aicore__ inline static int64_t GetCacheID(const int64_t idx);

protected:
    template <typename T>
    __aicore__ inline static void CastToFp32From(const LocalTensor<float>& dstTensor, const LocalTensor<T>& srcTensor,
                                                 const int64_t count);
    template <typename T>
    __aicore__ inline static void CastToFp32From(const LocalTensor<float>& dstTensor, const LocalTensor<T>& srcTensor,
                                                 const int64_t rowSize, const int64_t colSize, const int64_t stride);
    template <typename T>
    __aicore__ inline static void CastFromFp32To(const LocalTensor<T>& dstTensor, const LocalTensor<float>& srcTensor,
                                                 const int64_t count);
    template <typename T>
    __aicore__ inline static void CastFromFp32To(const LocalTensor<T>& dstTensor, const LocalTensor<float>& srcTensor,
                                                 const int64_t rowSize, const int64_t colSize, const int64_t stride);
    template <typename T>
    __aicore__ inline static void CopyIn(const LocalTensor<T>& dstTensor, const GlobalTensor<T>& srcTensor,
                                         const int64_t rowSize, const int64_t colSize, const int64_t dstStride,
                                         const int64_t srcStride);
    template <typename T>
    __aicore__ inline static void CopyIn(const LocalTensor<T>& dstTensor, const GlobalTensor<T>& srcTensor,
                                         const int64_t rowSize);
    template <typename T>
    __aicore__ inline static void CopyOut(const GlobalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor,
                                          const int64_t rowSize);
    template <typename T>
    __aicore__ inline static void CopyOut(const GlobalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor,
                                          const int64_t rowSize, const int64_t colSize, const int64_t dstStride,
                                          const int64_t srcStride);
    __aicore__ inline static void CopyUB2UB(const LocalTensor<float>& dstTensor, const LocalTensor<float>& srcTensor,
                                            const int64_t count);
    __aicore__ inline static void VectorAdd(const LocalTensor<float>& dstTensor, const LocalTensor<float>& src0Tensor,
                                            const LocalTensor<float>& src1Tensor, const int64_t count);
    __aicore__ inline static void VectorAdd(const LocalTensor<float>& dstTensor, const LocalTensor<float>& src0Tensor,
                                            const LocalTensor<float>& src1Tensor, const int64_t mSize,
                                            const int64_t nSize, const int64_t stride);
    __aicore__ inline static void VectorMul(const LocalTensor<float>& dstTensor, const LocalTensor<float>& src0Tensor,
                                            const LocalTensor<float>& src1Tensor, const int64_t count);
    __aicore__ inline static void NlastBroadcastMul(const LocalTensor<float>& dstTensor,
                                                    const LocalTensor<float>& src0Tensor,
                                                    const LocalTensor<float>& src1Tensor, const int64_t bSize,
                                                    const int64_t aSize);
    __aicore__ inline static void LastReduceSumSmallR(const LocalTensor<float>& dstTensor,
                                                      const LocalTensor<float>& srcTensor, const int64_t aSize,
                                                      const int64_t rSize, const int64_t stride);
    __aicore__ inline static void LastReduceSum(const LocalTensor<float>& dstTensor,
                                                const LocalTensor<float>& srcTensor,
                                                const LocalTensor<float>& reduceSumTempTensor, const int64_t aSize,
                                                const int64_t rSize, const int64_t stride);
    template <uint32_t RSize>
    __aicore__ inline static void NlastReduceSumSmallR(const LocalTensor<float>& dstTensor,
                                                       const LocalTensor<float>& srcTensor, const int64_t aSize,
                                                       const int64_t stride);
    __aicore__ inline static void NlastReduceSumSmallR(const LocalTensor<float>& dstTensor,
                                                       const LocalTensor<float>& srcTensor, const int64_t rSize,
                                                       const int64_t aSize, const int64_t stride);
    template <int32_t TailCount>
    __aicore__ inline static void NlastReduceSumLargeR(const LocalTensor<float>& dstTensor,
                                                       const LocalTensor<float>& srcTensor,
                                                       const LocalTensor<float>& reduceSumTempTensor,
                                                       const int64_t rSize, const int64_t aSize, const int64_t stride);
    __aicore__ inline static void NlastReduceSum(const LocalTensor<float>& dstTensor,
                                                 const LocalTensor<float>& srcTensor,
                                                 const LocalTensor<float>& reduceSumTempTensor, const int64_t rSize,
                                                 const int64_t aSize, const int64_t stride);
    __aicore__ inline static void UpdateCache(const LocalTensor<float>& dstTensor, const LocalTensor<float>& srcTensor,
                                              const int64_t cacheID, const int64_t stride, const int64_t count);
    __aicore__ inline static void Normalize(const LocalTensor<float>& dstTensor, const LocalTensor<float>& srcTensor,
                                            const LocalTensor<float>& meanTensor, const LocalTensor<float>& rstdTensor,
                                            const int64_t rowSize, const int64_t colSize);

protected:
    TPipe* pipe_;
}; // class LogSoftmaxGradOpsBase

// IMPL
__aicore__ inline int64_t LogSoftmaxGradOpsBase::FindNearestPower2(const int64_t value)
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

__aicore__ inline int64_t LogSoftmaxGradOpsBase::GetCacheID(const int64_t idx)
{
    return AscendC::ScalarGetCountOfValue<1>(idx ^ (idx + CONST_ONE)) - CONST_ONE;
}

template <typename T>
__aicore__ inline void LogSoftmaxGradOpsBase::CastToFp32From(const LocalTensor<float>& dstTensor,
                                                             const LocalTensor<T>& srcTensor, const int64_t count)
{
    // CastToFp32From T
    CastToFp32From<T>(dstTensor, srcTensor, CONST_ONE, count, CONST_ZERO);
}

template <typename T>
__simd_vf__ inline void CastToFp32FromVF(__ubuf__ float* dst, __ubuf__ T* src, uint16_t outerLoopTimes,
                                         uint16_t innerLoopTimes, uint32_t outerLoopSrcStride,
                                         uint32_t outerLoopDstStride, uint32_t innerLoopStride, int64_t colSize)
{
    uint32_t count;
    AscendC::Reg::RegTensor<float> fp32Reg;
    AscendC::Reg::RegTensor<T> b16Reg;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        count = static_cast<uint32_t>(colSize);
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            pMask = AscendC::Reg::UpdateMask<float>(count);
            AscendC::Reg::AddrReg arsrc = AscendC::Reg::CreateAddrReg<T>(i, outerLoopSrcStride, j, innerLoopStride);
            LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(b16Reg, (__ubuf__ T*)src, arsrc);
            Cast<float, T, castTraitFp16ToFp32>(fp32Reg, b16Reg, pMask);
            AscendC::Reg::AddrReg ardst = AscendC::Reg::CreateAddrReg<float>(i, outerLoopDstStride, j, innerLoopStride);
            StoreAlign((__ubuf__ float*)dst, fp32Reg, ardst, pMask);
        }
    }
}

template <typename T>
__aicore__ inline void LogSoftmaxGradOpsBase::CastToFp32From(const LocalTensor<float>& dstTensor,
                                                             const LocalTensor<T>& srcTensor, const int64_t rowSize,
                                                             const int64_t colSize, const int64_t stride)
{
    // CastToFp32From T
    uint16_t outerLoopTimes = static_cast<uint16_t>(rowSize);
    uint16_t innerLoopTimes = static_cast<uint16_t>(Ops::Base::CeilDiv(static_cast<int64_t>(colSize * sizeof(float)),
                                                                       static_cast<int64_t>(Ops::Base::GetVRegSize())));
    uint32_t outerLoopSrcStride = static_cast<uint32_t>(stride * CONST_TWO);
    uint32_t outerLoopDstStride = static_cast<uint32_t>(stride);
    uint32_t innerLoopStride = VL_FP32;
    if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
        __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
        __ubuf__ T* src = (__ubuf__ T*)srcTensor.GetPhyAddr();
        asc_vf_call<CastToFp32FromVF<T>>(dst, src, outerLoopTimes, innerLoopTimes, outerLoopSrcStride,
                                         outerLoopDstStride, innerLoopStride, colSize);
    }
}

template <typename T>
__aicore__ inline void LogSoftmaxGradOpsBase::CastFromFp32To(const LocalTensor<T>& dstTensor,
                                                             const LocalTensor<float>& srcTensor, const int64_t count)
{
    // CastFromFp32To T
    CastFromFp32To<T>(dstTensor, srcTensor, CONST_ONE, count, CONST_ZERO);
}

template <typename T>
__simd_vf__ inline void CastFromFp32ToVF(__ubuf__ T* dst, __ubuf__ float* src, uint16_t outerLoopTimes,
                                         uint16_t innerLoopTimes, uint32_t outerLoopSrcStride,
                                         uint32_t outerLoopDstStride, uint32_t innerLoopStride, int64_t colSize)
{
    uint32_t count;
    AscendC::Reg::RegTensor<float> fp32Reg;
    AscendC::Reg::RegTensor<T> b16Reg;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        count = static_cast<uint32_t>(colSize);
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            pMask = AscendC::Reg::UpdateMask<float>(count);
            // src 为 float, dst 为 T 元素宽, 偏移链相同但元素宽不同, 分别建址
            AscendC::Reg::AddrReg arsrc = AscendC::Reg::CreateAddrReg<float>(i, outerLoopSrcStride, j, innerLoopStride);
            AscendC::Reg::AddrReg ardst = AscendC::Reg::CreateAddrReg<T>(i, outerLoopDstStride, j, innerLoopStride);
            LoadAlign(fp32Reg, (__ubuf__ float*)src, arsrc);
            Cast<T, float, castTraitFp32ToFp16>(b16Reg, fp32Reg, pMask);
            StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>((__ubuf__ T*)dst, b16Reg, ardst, pMask);
        }
    }
}

template <typename T>
__aicore__ inline void LogSoftmaxGradOpsBase::CastFromFp32To(const LocalTensor<T>& dstTensor,
                                                             const LocalTensor<float>& srcTensor, const int64_t rowSize,
                                                             const int64_t colSize, const int64_t stride)
{
    // CastFromFp32To T
    uint16_t outerLoopTimes = static_cast<uint16_t>(rowSize);
    uint16_t innerLoopTimes = static_cast<uint16_t>(Ops::Base::CeilDiv(static_cast<int64_t>(colSize * sizeof(float)),
                                                                       static_cast<int64_t>(Ops::Base::GetVRegSize())));
    uint32_t outerLoopSrcStride = static_cast<uint32_t>(stride);
    uint32_t outerLoopDstStride = static_cast<uint32_t>(stride * CONST_TWO);
    uint32_t innerLoopStride = VL_FP32;
    if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
        __ubuf__ T* dst = (__ubuf__ T*)dstTensor.GetPhyAddr();
        __ubuf__ float* src = (__ubuf__ float*)srcTensor.GetPhyAddr();
        asc_vf_call<CastFromFp32ToVF<T>>(dst, src, outerLoopTimes, innerLoopTimes, outerLoopSrcStride,
                                         outerLoopDstStride, innerLoopStride, colSize);
    }
}

template <typename T>
__aicore__ inline void LogSoftmaxGradOpsBase::CopyIn(const LocalTensor<T>& dstTensor, const GlobalTensor<T>& srcTensor,
                                                     const int64_t rowSize, const int64_t colSize,
                                                     const int64_t dstStride, const int64_t srcStride)
{
    // CopyIn
    DataCopyExtParams params;
    params.blockCount = rowSize;
    params.blockLen = colSize * sizeof(T);
    params.srcStride = srcStride * sizeof(T) - params.blockLen;
    params.dstStride = (dstStride * sizeof(T) - ops::Aligned(static_cast<int64_t>(params.blockLen),
                                                             static_cast<int64_t>(Ops::Base::GetUbBlockSize()))) /
                       Ops::Base::GetUbBlockSize();
    DataCopyPadExtParams<T> padParams;
    padParams.isPad = false;
    DataCopyPad(dstTensor, srcTensor, params, padParams);
}

template <typename T>
__aicore__ inline void LogSoftmaxGradOpsBase::CopyIn(const LocalTensor<T>& dstTensor, const GlobalTensor<T>& srcTensor,
                                                     const int64_t rowSize)
{
    // CopyIn
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = rowSize * sizeof(T);
    DataCopyPadExtParams<T> padParams;
    padParams.isPad = false;
    DataCopyPad(dstTensor, srcTensor, params, padParams);
}

template <typename T>
__aicore__ inline void LogSoftmaxGradOpsBase::CopyOut(const GlobalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor,
                                                      const int64_t rowSize)
{
    // CopyOut
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = rowSize * sizeof(T);
    DataCopyPad(dstTensor, srcTensor, params);
}

template <typename T>
__aicore__ inline void LogSoftmaxGradOpsBase::CopyOut(const GlobalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor,
                                                      const int64_t rowSize, const int64_t colSize,
                                                      const int64_t dstStride, const int64_t srcStride)
{
    // CopyOut
    DataCopyExtParams params;
    params.blockCount = rowSize;
    params.blockLen = colSize * sizeof(T);
    params.dstStride = dstStride * sizeof(T) - params.blockLen;
    params.srcStride = (srcStride * sizeof(T) - ops::Aligned(static_cast<int64_t>(params.blockLen),
                                                             static_cast<int64_t>(Ops::Base::GetUbBlockSize()))) /
                       Ops::Base::GetUbBlockSize();
    DataCopyPad(dstTensor, srcTensor, params);
}

__aicore__ inline void LogSoftmaxGradOpsBase::CopyUB2UB(const LocalTensor<float>& dstTensor,
                                                        const LocalTensor<float>& srcTensor, const int64_t count)
{
    // CopyUB2UB
    DataCopy(
        dstTensor, srcTensor,
        ops::Aligned(static_cast<int64_t>(count), static_cast<int64_t>(Ops::Base::GetUbBlockSize() / sizeof(float))));
}

__simd_vf__ inline void VectorAddVF(__ubuf__ float* dst, __ubuf__ float* src0, __ubuf__ float* src1, uint16_t loopTimes,
                                    int64_t count)
{
    uint32_t sreg = static_cast<uint32_t>(count);
    AscendC::Reg::RegTensor<float> aReg, bReg, cReg;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < loopTimes; ++i) {
        AscendC::Reg::AddrReg ardst = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        AscendC::Reg::AddrReg arsrc1 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        AscendC::Reg::AddrReg arsrc0 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        pMask = AscendC::Reg::UpdateMask<float>(sreg);
        LoadAlign(aReg, (__ubuf__ float*)src0, arsrc0);
        LoadAlign(bReg, (__ubuf__ float*)src1, arsrc1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        Add<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, aReg, bReg, pMask);
#else
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
#endif
        StoreAlign((__ubuf__ float*)dst, aReg, ardst, pMask);
    }
}

__aicore__ inline void LogSoftmaxGradOpsBase::VectorAdd(const LocalTensor<float>& dstTensor,
                                                        const LocalTensor<float>& src0Tensor,
                                                        const LocalTensor<float>& src1Tensor, const int64_t count)
{
    // VectorAdd
    if (count <= 0) {
        return;
    }
    uint16_t loopTimes = Ops::Base::CeilDiv(static_cast<int64_t>(count * sizeof(float)),
                                            static_cast<int64_t>(Ops::Base::GetVRegSize()));
    __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
    __ubuf__ float* src0 = (__ubuf__ float*)src0Tensor.GetPhyAddr();
    __ubuf__ float* src1 = (__ubuf__ float*)src1Tensor.GetPhyAddr();
    asc_vf_call<VectorAddVF>(dst, src0, src1, loopTimes, count);
}

__simd_vf__ inline void VectorAddStrideVF(__ubuf__ float* dst, __ubuf__ float* src0, __ubuf__ float* src1,
                                          uint16_t outerLoopTimes, uint16_t innerLoopTimes, uint32_t outerLoopStride,
                                          uint32_t innerLoopStride, int64_t nSize)
{
    uint32_t count = nSize;
    AscendC::Reg::RegTensor<float> aReg, bReg, cReg;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        pMask = AscendC::Reg::UpdateMask<float>(count);
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            AscendC::Reg::AddrReg arsrc1 = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride, j, innerLoopStride);
            AscendC::Reg::AddrReg arsrc0 = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride, j, innerLoopStride);
            LoadAlign(aReg, (__ubuf__ float*)src0, arsrc0);
            LoadAlign(bReg, (__ubuf__ float*)src1, arsrc1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            Add<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, aReg, bReg, pMask);
#else
            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
            Move<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
#endif
            AscendC::Reg::AddrReg ardst = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride, j, innerLoopStride);
            StoreAlign((__ubuf__ float*)dst, aReg, ardst, pMask);
        }
    }
}

__aicore__ inline void LogSoftmaxGradOpsBase::VectorAdd(const LocalTensor<float>& dstTensor,
                                                        const LocalTensor<float>& src0Tensor,
                                                        const LocalTensor<float>& src1Tensor, const int64_t mSize,
                                                        const int64_t nSize, const int64_t stride)
{
    // VectorAdd
    uint16_t outerLoopTimes = Ops::Base::CeilDiv(static_cast<int64_t>(nSize * sizeof(float)),
                                                 static_cast<int64_t>(Ops::Base::GetVRegSize()));
    uint16_t innerLoopTimes = mSize;
    uint32_t outerLoopStride = VL_FP32;
    uint32_t innerLoopStride = stride;
    __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
    __ubuf__ float* src0 = (__ubuf__ float*)src0Tensor.GetPhyAddr();
    __ubuf__ float* src1 = (__ubuf__ float*)src1Tensor.GetPhyAddr();
    asc_vf_call<VectorAddStrideVF>(dst, src0, src1, outerLoopTimes, innerLoopTimes, outerLoopStride, innerLoopStride,
                                   nSize);
}

__simd_vf__ inline void VectorMulVF(__ubuf__ float* dst, __ubuf__ float* src0, __ubuf__ float* src1, uint16_t loopTimes,
                                    int64_t count)
{
    uint32_t sreg = static_cast<uint32_t>(count);
    AscendC::Reg::RegTensor<float> aReg, bReg, cReg;
    AscendC::Reg::MaskReg pMask;

    for (uint16_t i = 0; i < loopTimes; ++i) {
        AscendC::Reg::AddrReg ardst = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        AscendC::Reg::AddrReg arsrc1 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        AscendC::Reg::AddrReg arsrc0 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        pMask = AscendC::Reg::UpdateMask<float>(sreg);
        LoadAlign(aReg, (__ubuf__ float*)src0, arsrc0);
        LoadAlign(bReg, (__ubuf__ float*)src1, arsrc1);
        Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
        StoreAlign((__ubuf__ float*)dst, cReg, ardst, pMask);
    }
}

__aicore__ inline void LogSoftmaxGradOpsBase::VectorMul(const LocalTensor<float>& dstTensor,
                                                        const LocalTensor<float>& src0Tensor,
                                                        const LocalTensor<float>& src1Tensor, const int64_t count)
{
    // VectorMul
    if (count <= 0) {
        return;
    }
    uint16_t loopTimes = Ops::Base::CeilDiv(static_cast<int64_t>(count * sizeof(float)),
                                            static_cast<int64_t>(Ops::Base::GetVRegSize()));
    __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
    __ubuf__ float* src0 = (__ubuf__ float*)src0Tensor.GetPhyAddr();
    __ubuf__ float* src1 = (__ubuf__ float*)src1Tensor.GetPhyAddr();
    asc_vf_call<VectorMulVF>(dst, src0, src1, loopTimes, count);
}

__simd_vf__ inline void NlastBroadcastMulVF(__ubuf__ float* dst, __ubuf__ float* src0, __ubuf__ float* src1,
                                            uint16_t outerLoopTimes, uint16_t innerLoopTimes, uint32_t outerLoopStride,
                                            uint32_t innerLoopStride, int64_t aSize)
{
    uint32_t count = static_cast<uint32_t>(aSize);
    AscendC::Reg::RegTensor<float> aReg, bReg, cReg;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        pMask = AscendC::Reg::UpdateMask<float>(count);
        // src1 一维 i 步进(外层广播行)
        AscendC::Reg::AddrReg arsrc1 = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride);
        LoadAlign(bReg, (__ubuf__ float*)src1, arsrc1);
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            AscendC::Reg::AddrReg arsrc0 = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride, j, innerLoopStride);
            AscendC::Reg::AddrReg ardst = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride, j, innerLoopStride);
            LoadAlign(aReg, (__ubuf__ float*)src0, arsrc0);
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
            StoreAlign((__ubuf__ float*)dst, cReg, ardst, pMask);
        }
    }
}

__aicore__ inline void LogSoftmaxGradOpsBase::NlastBroadcastMul(const LocalTensor<float>& dstTensor,
                                                                const LocalTensor<float>& src0Tensor,
                                                                const LocalTensor<float>& src1Tensor,
                                                                const int64_t bSize, const int64_t aSize)
{
    // NlastBroadcastMul
    if (bSize <= 0) {
        return;
    }
    if (aSize <= 0) {
        return;
    }
    uint16_t outerLoopTimes = Ops::Base::CeilDiv(static_cast<int64_t>(aSize * sizeof(float)),
                                                 static_cast<int64_t>(Ops::Base::GetVRegSize()));
    uint16_t innerLoopTimes = bSize;
    uint32_t outerLoopStride = VL_FP32;
    uint32_t innerLoopStride = aSize;
    __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
    __ubuf__ float* src0 = (__ubuf__ float*)src0Tensor.GetPhyAddr();
    __ubuf__ float* src1 = (__ubuf__ float*)src1Tensor.GetPhyAddr();
    asc_vf_call<NlastBroadcastMulVF>(dst, src0, src1, outerLoopTimes, innerLoopTimes, outerLoopStride, innerLoopStride,
                                     aSize);
}

__simd_vf__ inline void LastReduceSumSmallR1VF(__ubuf__ float* dst, __ubuf__ float* src, uint16_t loopTimes,
                                               int64_t stride, int64_t rSize)
{
    uint32_t count = static_cast<uint32_t>(rSize);
    AscendC::Reg::RegTensor<float> aReg, bReg;
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
    AscendC::Reg::UnalignRegForStore UReg;
    for (uint16_t i = 0; i < loopTimes; ++i) {
        AscendC::Reg::AddrReg arsrc = AscendC::Reg::CreateAddrReg<float>(i, stride);
        LoadAlign(aReg, (__ubuf__ float*)src, arsrc);
        Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pMask);
        AscendC::Reg::StoreUnAlign((__ubuf__ float*&)dst, bReg, UReg, 1);
    }
    AscendC::Reg::StoreUnAlignPost((__ubuf__ float*&)dst, UReg, 0);
}

__simd_vf__ inline void LastReduceSumSmallR2VF(__ubuf__ float* dst, __ubuf__ float* src0, __ubuf__ float* src1,
                                               uint16_t loopTimes, int64_t stride, int64_t rSize)
{
    uint32_t count = static_cast<uint32_t>(rSize - VL_FP32);
    AscendC::Reg::RegTensor<float> aReg, bReg, cReg;
    AscendC::Reg::UnalignRegForStore UReg;
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    for (uint16_t i = 0; i < loopTimes; ++i) {
        AscendC::Reg::AddrReg arsrc0 = AscendC::Reg::CreateAddrReg<float>(i, stride);
        AscendC::Reg::AddrReg arsrc1 = AscendC::Reg::CreateAddrReg<float>(i, stride);
        LoadAlign(aReg, (__ubuf__ float*)src0, arsrc0);
        LoadAlign(bReg, (__ubuf__ float*)src1, arsrc1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        Add<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, aReg, bReg, pMask);
#else
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
#endif
        Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pFull);
        AscendC::Reg::StoreUnAlign((__ubuf__ float*&)dst, bReg, UReg, 1);
    }
    AscendC::Reg::StoreUnAlignPost((__ubuf__ float*&)dst, UReg, 0);
}

__aicore__ inline void LogSoftmaxGradOpsBase::LastReduceSumSmallR(const LocalTensor<float>& dstTensor,
                                                                  const LocalTensor<float>& srcTensor,
                                                                  const int64_t aSize, const int64_t rSize,
                                                                  const int64_t stride)
{
    // LastReduceSumSmallR
    if (aSize <= 0) {
        return;
    }
    if (rSize <= 0) {
        return;
    }
    if (rSize > CONST_TWO * VL_FP32) {
        return;
    }

    uint16_t loopTimes = aSize;
    if (rSize <= VL_FP32) {
        __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
        __ubuf__ float* src = (__ubuf__ float*)srcTensor.GetPhyAddr();
        asc_vf_call<LastReduceSumSmallR1VF>(dst, src, loopTimes, stride, rSize);
    } else {
        __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
        __ubuf__ float* src0 = (__ubuf__ float*)srcTensor.GetPhyAddr();
        __ubuf__ float* src1 = (__ubuf__ float*)srcTensor.GetPhyAddr() + VL_FP32;
        asc_vf_call<LastReduceSumSmallR2VF>(dst, src0, src1, loopTimes, stride, rSize);
    }
}

// （块内 reduceSumTempTensor.GetPhyAddr() 由包装取值后经 reduceSumTempBase 传入）
__simd_vf__ inline void LastReduceSumVF(__ubuf__ float* reduceSumTempBase, __ubuf__ float* foldSrcA,
                                        __ubuf__ float* foldSrcB, __ubuf__ float* tailSrcA, __ubuf__ float* tailSrcB,
                                        __ubuf__ float* unFoldSrc, uint16_t outerLoopTimes, uint16_t mainFoldLoopTimes,
                                        uint16_t tailFoldLoopTimes, uint16_t unFoldLoopTimes, uint32_t outerLoopStride,
                                        uint32_t innerLoopStride, uint32_t outerLoopDstStride,
                                        uint32_t tailFoldElemCount)
{
    __ubuf__ float* dst = (__ubuf__ float*)reduceSumTempBase;
    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::UnalignRegForStore UReg;

    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        dst = (__ubuf__ float*)reduceSumTempBase + i * outerLoopDstStride;
        for (uint16_t j = 0; j < mainFoldLoopTimes; ++j) {
            AscendC::Reg::RegTensor<float> aReg, bReg, cReg, dReg;
            AscendC::Reg::AddrReg arfoldSrcA = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride, j,
                                                                                  innerLoopStride);
            LoadAlign(aReg, (__ubuf__ float*)foldSrcA, arfoldSrcA);
            AscendC::Reg::AddrReg arfoldSrcB = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride, j,
                                                                                  innerLoopStride);
            LoadAlign(bReg, (__ubuf__ float*)foldSrcB, arfoldSrcB);
            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pFull);
            Reduce<AscendC::Reg::ReduceType::SUM>(dReg, cReg, pFull);
            AscendC::Reg::StoreUnAlign((__ubuf__ float*&)dst, dReg, UReg, 1);
        }
        for (uint16_t j = 0; j < tailFoldLoopTimes; ++j) {
            uint32_t count = static_cast<uint32_t>(tailFoldElemCount);
            AscendC::Reg::RegTensor<float> aReg, bReg, cReg;
            AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
            AscendC::Reg::AddrReg artailSrcA = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride, j,
                                                                                  innerLoopStride);
            LoadAlign(aReg, (__ubuf__ float*)tailSrcA, artailSrcA);
            AscendC::Reg::AddrReg artailSrcB = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride, j,
                                                                                  innerLoopStride);
            LoadAlign(bReg, (__ubuf__ float*)tailSrcB, artailSrcB);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            Add<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, aReg, bReg, pMask);
#else
            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
            Move<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
#endif
            Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pFull);
            AscendC::Reg::StoreUnAlign((__ubuf__ float*&)dst, bReg, UReg, 1);
        }
        for (uint16_t j = 0; j < unFoldLoopTimes; ++j) {
            AscendC::Reg::RegTensor<float> aReg, bReg;
            AscendC::Reg::AddrReg arunFoldSrc = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride, j,
                                                                                   innerLoopStride);
            LoadAlign(aReg, (__ubuf__ float*)unFoldSrc, arunFoldSrc);
            Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pFull);
            AscendC::Reg::StoreUnAlign((__ubuf__ float*&)dst, bReg, UReg, 1);
        }
        AscendC::Reg::StoreUnAlignPost((__ubuf__ float*&)dst, UReg, 0);
    }
}

__aicore__ inline void LogSoftmaxGradOpsBase::LastReduceSum(const LocalTensor<float>& dstTensor,
                                                            const LocalTensor<float>& srcTensor,
                                                            const LocalTensor<float>& reduceSumTempTensor,
                                                            const int64_t aSize, const int64_t rSize,
                                                            const int64_t stride)
{
    // LastReduceSum
    if (aSize <= 0) {
        return;
    }
    if (rSize <= 0) {
        return;
    }
    if (rSize <= CONST_TWO * VL_FP32) {
        LastReduceSumSmallR(dstTensor, srcTensor, aSize, rSize, stride);
        return;
    }

    int64_t ceilVLCount = Ops::Base::CeilDiv(static_cast<int64_t>(rSize * sizeof(float)),
                                             static_cast<int64_t>(Ops::Base::GetVRegSize()));
    int64_t floorVLCount = ops::FloorDiv(static_cast<int64_t>(rSize * sizeof(float)),
                                         static_cast<int64_t>(Ops::Base::GetVRegSize()));
    int64_t foldPoint = FindNearestPower2(ceilVLCount);

    uint16_t outerLoopTimes = aSize;
    uint16_t tailFoldLoopTimes = ceilVLCount - floorVLCount;
    uint32_t tailFoldElemCount = static_cast<uint32_t>(rSize - floorVLCount * VL_FP32);
    uint16_t mainFoldLoopTimes = floorVLCount - foldPoint;
    uint16_t unFoldLoopTimes = foldPoint + foldPoint - ceilVLCount;
    uint32_t outerLoopStride = stride;
    uint32_t innerLoopStride = VL_FP32;
    uint32_t outerLoopDstStride = ops::Aligned(static_cast<int64_t>(foldPoint),
                                               static_cast<int64_t>(Ops::Base::GetUbBlockSize() / sizeof(float)));

    int64_t foldSrcBOffset = foldPoint * VL_FP32;
    int64_t tailSrcAOffset = mainFoldLoopTimes * VL_FP32;
    int64_t tailSrcBOffset = floorVLCount * VL_FP32;
    int64_t unFoldSrcOffset = (mainFoldLoopTimes + tailFoldLoopTimes) * VL_FP32;

    __ubuf__ float* reduceSumTempBase = (__ubuf__ float*)reduceSumTempTensor.GetPhyAddr();
    __ubuf__ float* foldSrcA = (__ubuf__ float*)srcTensor.GetPhyAddr();
    __ubuf__ float* foldSrcB = (__ubuf__ float*)srcTensor.GetPhyAddr() + foldSrcBOffset;
    __ubuf__ float* tailSrcA = (__ubuf__ float*)srcTensor.GetPhyAddr() + tailSrcAOffset;
    __ubuf__ float* tailSrcB = (__ubuf__ float*)srcTensor.GetPhyAddr() + tailSrcBOffset;
    __ubuf__ float* unFoldSrc = (__ubuf__ float*)srcTensor.GetPhyAddr() + unFoldSrcOffset;
    asc_vf_call<LastReduceSumVF>(reduceSumTempBase, foldSrcA, foldSrcB, tailSrcA, tailSrcB, unFoldSrc, outerLoopTimes,
                                 mainFoldLoopTimes, tailFoldLoopTimes, unFoldLoopTimes, outerLoopStride,
                                 innerLoopStride, outerLoopDstStride, tailFoldElemCount);
    LastReduceSumSmallR(dstTensor, reduceSumTempTensor, aSize, foldPoint, outerLoopDstStride);
}

// 嵌套 helper（模式 B）：仅被下方 NlastReduceSumSmallR2VF / NlastReduceSumLargeRVF 的 VF 体内调用
// （原 __aicore__ 标记改为 __simd_callee__，签名与递归结构不变）
template <uint32_t RSize, int32_t TailCount = -1, int32_t Index = 0, int32_t Depth = 1>
struct NlastDichotomyAdd {
    __simd_callee__ static inline void LoadAndAccumulate(AscendC::Reg::RegTensor<float>& acc, __ubuf__ float*& srcA,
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
    __simd_callee__ static inline void LoadAndAccumulate(AscendC::Reg::RegTensor<float>& acc, __ubuf__ float*& srcA,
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
    __simd_callee__ static inline void LoadAndAccumulate(AscendC::Reg::RegTensor<float>& acc, __ubuf__ float*& srcA,
                                                         __ubuf__ float*& srcB, AscendC::Reg::MaskReg& pMask,
                                                         uint32_t stride)
    {
        AscendC::Reg::RegTensor<float> aReg, bReg;
        LoadAlign(aReg, (__ubuf__ float*)srcA);
        LoadAlign(bReg, (__ubuf__ float*)srcB);
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(acc, aReg, bReg, pMask);
    }
    __simd_callee__ static inline void LoadAndAccumulate(AscendC::Reg::RegTensor<float>& acc, __ubuf__ float*& srcA,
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
    __simd_callee__ static inline void LoadAndAccumulate(AscendC::Reg::RegTensor<float>& acc, __ubuf__ float*& srcA,
                                                         __ubuf__ float*& srcB, AscendC::Reg::MaskReg& pMask,
                                                         uint32_t stride)
    {
        AscendC::Reg::RegTensor<float> aReg, bReg;
        LoadAlign(aReg, (__ubuf__ float*)srcA);
        LoadAlign(bReg, (__ubuf__ float*)srcB);
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(acc, aReg, bReg, pMask);
    }
    __simd_callee__ static inline void LoadAndAccumulate(AscendC::Reg::RegTensor<float>& acc, __ubuf__ float*& srcA,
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
    __simd_callee__ static inline void LoadAndAccumulate(AscendC::Reg::RegTensor<float>& acc, __ubuf__ float*& srcA,
                                                         __ubuf__ float*& srcB, AscendC::Reg::MaskReg& pMask,
                                                         uint32_t stride)
    {
        LoadAlign(acc, (__ubuf__ float*)srcA);
    }
};

__simd_vf__ inline void NlastReduceSumSmallR1VF(__ubuf__ float* dst, __ubuf__ float* src, uint16_t loopTimes,
                                                int64_t aSize)
{
    uint32_t count = static_cast<uint32_t>(aSize);
    AscendC::Reg::RegTensor<float> aReg;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < loopTimes; ++i) {
        AscendC::Reg::AddrReg arsrc = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        AscendC::Reg::AddrReg ardst = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        pMask = AscendC::Reg::UpdateMask<float>(count);
        LoadAlign(aReg, (__ubuf__ float*)src, arsrc);
        StoreAlign((__ubuf__ float*)dst, aReg, ardst, pMask);
    }
}

// 块内 NlastDichotomyAdd<RSize>::LoadAndAccumulate 为 __simd_callee__ 嵌套 helper
template <uint32_t RSize>
__simd_vf__ inline void NlastReduceSumSmallR2VF(__ubuf__ float* dst, __ubuf__ float* srcA, __ubuf__ float* srcB,
                                                uint16_t loopTimes, int64_t aSize, int64_t stride)
{
    uint32_t count = static_cast<uint32_t>(aSize);
    AscendC::Reg::RegTensor<float> aReg;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < loopTimes; ++i) {
        __ubuf__ float* curSrcA = srcA + i * VL_FP32;
        __ubuf__ float* curSrcB = srcB + i * VL_FP32;
        AscendC::Reg::AddrReg ardst = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        pMask = AscendC::Reg::UpdateMask<float>(count);
        NlastDichotomyAdd<RSize>::LoadAndAccumulate(aReg, curSrcA, curSrcB, pMask, stride);
        StoreAlign((__ubuf__ float*)dst, aReg, ardst, pMask);
    }
}

template <uint32_t RSize>
__aicore__ inline void LogSoftmaxGradOpsBase::NlastReduceSumSmallR(const LocalTensor<float>& dstTensor,
                                                                   const LocalTensor<float>& srcTensor,
                                                                   const int64_t aSize, const int64_t stride)
{
    // NlastReduceSumSmallR
    uint16_t loopTimes = Ops::Base::CeilDiv(static_cast<int64_t>(aSize * sizeof(float)),
                                            static_cast<int64_t>(Ops::Base::GetVRegSize()));
    if constexpr (RSize == 1) {
        __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
        __ubuf__ float* src = (__ubuf__ float*)srcTensor.GetPhyAddr();
        asc_vf_call<NlastReduceSumSmallR1VF>(dst, src, loopTimes, aSize);
    } else {
        __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
        __ubuf__ float* srcA = (__ubuf__ float*)srcTensor.GetPhyAddr();
        __ubuf__ float* srcB = (__ubuf__ float*)srcTensor.GetPhyAddr() + stride;
        asc_vf_call<NlastReduceSumSmallR2VF<RSize>>(dst, srcA, srcB, loopTimes, aSize, stride);
    }
}

__aicore__ inline void LogSoftmaxGradOpsBase::NlastReduceSumSmallR(const LocalTensor<float>& dstTensor,
                                                                   const LocalTensor<float>& srcTensor,
                                                                   const int64_t rSize, const int64_t aSize,
                                                                   const int64_t stride)
{
    // NlastReduceSumSmallR
    if (aSize <= CONST_ZERO) {
        return;
    }
    if (rSize == CONST_ONE) {
        NlastReduceSumSmallR<CONST_ONE>(dstTensor, srcTensor, aSize, stride);
    } else if (rSize == CONST_TWO) {
        NlastReduceSumSmallR<CONST_TWO>(dstTensor, srcTensor, aSize, stride);
    } else if (rSize == CONST_THREE) {
        NlastReduceSumSmallR<CONST_THREE>(dstTensor, srcTensor, aSize, stride);
    } else if (rSize == CONST_FOUR) {
        NlastReduceSumSmallR<CONST_FOUR>(dstTensor, srcTensor, aSize, stride);
    } else if (rSize == CONST_FIVE) {
        NlastReduceSumSmallR<CONST_FIVE>(dstTensor, srcTensor, aSize, stride);
    } else if (rSize == CONST_SIX) {
        NlastReduceSumSmallR<CONST_SIX>(dstTensor, srcTensor, aSize, stride);
    } else if (rSize == CONST_SEVEN) {
        NlastReduceSumSmallR<CONST_SEVEN>(dstTensor, srcTensor, aSize, stride);
    } else if (rSize == CONST_EIGHT) {
        NlastReduceSumSmallR<CONST_EIGHT>(dstTensor, srcTensor, aSize, stride);
    }
}

// 块内 reduceSumTempTensor/srcTensor.GetPhyAddr() 由包装取值后经 reduceSumTempBase/srcBase 传入，
// NlastDichotomyAdd<...>::LoadAndAccumulate 为 __simd_callee__ 嵌套 helper
template <int32_t TailCount>
__simd_vf__ inline void NlastReduceSumLargeRVF(__ubuf__ float* reduceSumTempBase, __ubuf__ float* srcBase,
                                               uint16_t outerLoopTimes, uint16_t mainFoldLoopTimes,
                                               uint16_t tailFoldLoopTimes, uint16_t unFoldLoopTimes,
                                               uint32_t foldOffset, uint32_t srcStride, uint32_t unFoldSrcOffset,
                                               uint32_t unFoldDstOffset, uint32_t outerLoopStride,
                                               uint32_t innerLoopStride, int64_t aSize, int64_t stride)
{
    constexpr static uint32_t COMPRESSION = 8;
    uint32_t count = static_cast<uint32_t>(aSize);
    AscendC::Reg::RegTensor<float> aReg;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        pMask = plt_b32(count, POST_UPDATE);
        for (uint16_t j = 0; j < mainFoldLoopTimes; ++j) {
            __ubuf__ float* dst = (__ubuf__ float*)reduceSumTempBase + i * outerLoopStride + j * innerLoopStride;
            __ubuf__ float* srcA = (__ubuf__ float*)srcBase + i * outerLoopStride + j * srcStride;
            __ubuf__ float* srcB = (__ubuf__ float*)srcBase + stride + i * outerLoopStride + j * srcStride;
            NlastDichotomyAdd<COMPRESSION>::LoadAndAccumulate(aReg, srcA, srcB, pMask, stride, foldOffset);
            StoreAlign((__ubuf__ float*)dst, aReg, pMask);
        }
        for (uint16_t j = 0; j < tailFoldLoopTimes; ++j) {
            __ubuf__ float* dst = (__ubuf__ float*)reduceSumTempBase + i * outerLoopStride +
                                  mainFoldLoopTimes * innerLoopStride;
            __ubuf__ float* srcA = (__ubuf__ float*)srcBase + i * outerLoopStride + mainFoldLoopTimes * srcStride;
            __ubuf__ float* srcB = (__ubuf__ float*)srcBase + stride + i * outerLoopStride +
                                   mainFoldLoopTimes * srcStride;
            NlastDichotomyAdd<COMPRESSION, TailCount>::LoadAndAccumulate(aReg, srcA, srcB, pMask, stride, foldOffset);
            StoreAlign((__ubuf__ float*)dst, aReg, pMask);
        }
        for (uint16_t j = 0; j < unFoldLoopTimes; ++j) {
            __ubuf__ float* dst = (__ubuf__ float*)reduceSumTempBase + unFoldDstOffset + i * outerLoopStride +
                                  j * innerLoopStride;
            __ubuf__ float* srcA = (__ubuf__ float*)srcBase + unFoldSrcOffset + i * outerLoopStride + j * srcStride;
            __ubuf__ float* srcB = (__ubuf__ float*)srcBase + unFoldSrcOffset + stride + i * outerLoopStride +
                                   j * srcStride;
            NlastDichotomyAdd<COMPRESSION>::LoadAndAccumulate(aReg, srcA, srcB, pMask, stride);
            StoreAlign((__ubuf__ float*)dst, aReg, pMask);
        }
    }
}

template <int32_t TailCount>
__aicore__ inline void LogSoftmaxGradOpsBase::NlastReduceSumLargeR(const LocalTensor<float>& dstTensor,
                                                                   const LocalTensor<float>& srcTensor,
                                                                   const LocalTensor<float>& reduceSumTempTensor,
                                                                   const int64_t rSize, const int64_t aSize,
                                                                   const int64_t stride)
{
    // NlastReduceSumLargeR
    constexpr static uint32_t COMPRESSION = 8;
    int64_t foldPoint = FindNearestPower2(rSize);
    uint16_t outerLoopTimes = Ops::Base::CeilDiv(static_cast<int64_t>(aSize * sizeof(float)),
                                                 static_cast<int64_t>(Ops::Base::GetVRegSize()));
    uint16_t mainFoldLoopTimes = ops::FloorDiv(static_cast<int64_t>(rSize - foldPoint),
                                               static_cast<int64_t>(COMPRESSION));
    uint16_t tailFoldLoopTimes = Ops::Base::CeilDiv(static_cast<int64_t>(rSize - foldPoint),
                                                    static_cast<int64_t>(COMPRESSION)) -
                                 mainFoldLoopTimes;
    uint16_t unFoldLoopTimes = (foldPoint / COMPRESSION) - Ops::Base::CeilDiv(static_cast<int64_t>(rSize - foldPoint),
                                                                              static_cast<int64_t>(COMPRESSION));
    uint32_t foldOffset = foldPoint * stride;
    uint32_t srcStride = COMPRESSION * stride;
    uint32_t unFoldSrcOffset = Ops::Base::CeilDiv(static_cast<int64_t>(rSize - foldPoint),
                                                  static_cast<int64_t>(COMPRESSION)) *
                               COMPRESSION * stride;
    uint32_t unFoldDstOffset = Ops::Base::CeilDiv(static_cast<int64_t>(rSize - foldPoint),
                                                  static_cast<int64_t>(COMPRESSION)) *
                               stride;
    uint32_t outerLoopStride = VL_FP32;
    uint32_t innerLoopStride = stride;
    uint32_t tailFoldVLCount = rSize - ops::FloorDiv(static_cast<int64_t>(rSize), static_cast<int64_t>(COMPRESSION)) *
                                           COMPRESSION;
    __ubuf__ float* reduceSumTempBase = (__ubuf__ float*)reduceSumTempTensor.GetPhyAddr();
    __ubuf__ float* srcBase = (__ubuf__ float*)srcTensor.GetPhyAddr();
    asc_vf_call<NlastReduceSumLargeRVF<TailCount>>(
        reduceSumTempBase, srcBase, outerLoopTimes, mainFoldLoopTimes, tailFoldLoopTimes, unFoldLoopTimes, foldOffset,
        srcStride, unFoldSrcOffset, unFoldDstOffset, outerLoopStride, innerLoopStride, aSize, stride);
    NlastReduceSumSmallR(dstTensor, reduceSumTempTensor, (foldPoint / COMPRESSION), aSize, stride);
}

__aicore__ inline void LogSoftmaxGradOpsBase::NlastReduceSum(const LocalTensor<float>& dstTensor,
                                                             const LocalTensor<float>& srcTensor,
                                                             const LocalTensor<float>& reduceSumTempTensor,
                                                             const int64_t rSize, const int64_t aSize,
                                                             const int64_t stride)
{
    // NlastReduceSum
    if (rSize <= 0) {
        return;
    }
    if (aSize <= 0) {
        return;
    }
    if (rSize <= CONST_EIGHT) {
        NlastReduceSumSmallR(dstTensor, srcTensor, rSize, aSize, stride);
        return;
    }

    constexpr static uint32_t COMPRESSION = 8;
    int32_t tailCount = rSize -
                        ops::FloorDiv(static_cast<int64_t>(rSize), static_cast<int64_t>(COMPRESSION)) * COMPRESSION;
    if (tailCount == CONST_ZERO) {
        NlastReduceSumLargeR<CONST_ZERO>(dstTensor, srcTensor, reduceSumTempTensor, rSize, aSize, stride);
    } else if (tailCount == CONST_ONE) {
        NlastReduceSumLargeR<CONST_ONE>(dstTensor, srcTensor, reduceSumTempTensor, rSize, aSize, stride);
    } else if (tailCount == CONST_TWO) {
        NlastReduceSumLargeR<CONST_TWO>(dstTensor, srcTensor, reduceSumTempTensor, rSize, aSize, stride);
    } else if (tailCount == CONST_THREE) {
        NlastReduceSumLargeR<CONST_THREE>(dstTensor, srcTensor, reduceSumTempTensor, rSize, aSize, stride);
    } else if (tailCount == CONST_FOUR) {
        NlastReduceSumLargeR<CONST_FOUR>(dstTensor, srcTensor, reduceSumTempTensor, rSize, aSize, stride);
    } else if (tailCount == CONST_FIVE) {
        NlastReduceSumLargeR<CONST_FIVE>(dstTensor, srcTensor, reduceSumTempTensor, rSize, aSize, stride);
    } else if (tailCount == CONST_SIX) {
        NlastReduceSumLargeR<CONST_SIX>(dstTensor, srcTensor, reduceSumTempTensor, rSize, aSize, stride);
    } else if (tailCount == CONST_SEVEN) {
        NlastReduceSumLargeR<CONST_SEVEN>(dstTensor, srcTensor, reduceSumTempTensor, rSize, aSize, stride);
    } else if (tailCount == CONST_EIGHT) {
        NlastReduceSumLargeR<CONST_EIGHT>(dstTensor, srcTensor, reduceSumTempTensor, rSize, aSize, stride);
    }
}

__simd_vf__ inline void UpdateCacheVF(__ubuf__ float* dst, __ubuf__ float* cah, __ubuf__ float* src,
                                      uint16_t outerLoopTimes, uint16_t innerLoopTimes, uint32_t outerLoopStride,
                                      uint32_t innerLoopStride, int64_t count)
{
    uint32_t sreg = static_cast<uint32_t>(count);
    AscendC::Reg::RegTensor<float> aReg, bReg;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        // src/cah 一维 i 步进(共用); dst 二维 i/j 步进
        AscendC::Reg::AddrReg arsrc = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride);
        AscendC::Reg::AddrReg arcah = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride);
        pMask = AscendC::Reg::UpdateMask<float>(sreg);
        LoadAlign(aReg, (__ubuf__ float*)src, arsrc);
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            AscendC::Reg::AddrReg ardst = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride, j, innerLoopStride);
            LoadAlign(bReg, (__ubuf__ float*)dst, ardst);
            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
        }
        StoreAlign((__ubuf__ float*)cah, aReg, arcah, pMask);
    }
}

__aicore__ inline void LogSoftmaxGradOpsBase::UpdateCache(const LocalTensor<float>& dstTensor,
                                                          const LocalTensor<float>& srcTensor, const int64_t cacheID,
                                                          const int64_t stride, const int64_t count)
{
    // UpdateCache
    uint16_t outerLoopTimes = Ops::Base::CeilDiv(static_cast<int64_t>(count * sizeof(float)),
                                                 static_cast<int64_t>(Ops::Base::GetVRegSize()));
    uint16_t innerLoopTimes = cacheID;
    uint32_t outerLoopStride = VL_FP32;
    uint32_t innerLoopStride = stride;
    __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
    __ubuf__ float* cah = (__ubuf__ float*)dstTensor.GetPhyAddr() + cacheID * stride;
    __ubuf__ float* src = (__ubuf__ float*)srcTensor.GetPhyAddr();
    asc_vf_call<UpdateCacheVF>(dst, cah, src, outerLoopTimes, innerLoopTimes, outerLoopStride, innerLoopStride, count);
}

__simd_vf__ inline void NormalizeVF(__ubuf__ float* dst, __ubuf__ float* src, __ubuf__ float* mean,
                                    __ubuf__ float* rstd, uint16_t outerLoopTimes, uint16_t innerLoopTimes,
                                    uint32_t outerLoopStride, uint32_t innerLoopStride, int64_t colSize)
{
    uint32_t count;
    AscendC::Reg::RegTensor<float> aReg, bReg, cReg;
    AscendC::Reg::RegTensor<float> meanReg, rstdReg;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        count = static_cast<uint32_t>(colSize);
        AscendC::Reg::AddrReg armeanbrc = AscendC::Reg::CreateAddrReg<float>(i, 1);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(meanReg, (__ubuf__ float*)mean, armeanbrc);
        AscendC::Reg::AddrReg arrstdbrc = AscendC::Reg::CreateAddrReg<float>(i, 1);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, (__ubuf__ float*)rstd, arrstdbrc);
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            AscendC::Reg::AddrReg arsrc = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride, j, innerLoopStride);
            AscendC::Reg::AddrReg ardst = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride, j, innerLoopStride);
            pMask = AscendC::Reg::UpdateMask<float>(count);
            LoadAlign(aReg, (__ubuf__ float*)src, arsrc);
            Sub<float, AscendC::Reg::MaskMergeMode::ZEROING>(bReg, aReg, meanReg, pMask);
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, bReg, rstdReg, pMask);
            StoreAlign((__ubuf__ float*)dst, cReg, ardst, pMask);
        }
    }
}

__aicore__ inline void LogSoftmaxGradOpsBase::Normalize(const LocalTensor<float>& dstTensor,
                                                        const LocalTensor<float>& srcTensor,
                                                        const LocalTensor<float>& meanTensor,
                                                        const LocalTensor<float>& rstdTensor, const int64_t rowSize,
                                                        const int64_t colSize)
{
    // Normalize
    uint16_t outerLoopTimes = rowSize;
    uint16_t innerLoopTimes = Ops::Base::CeilDiv(static_cast<int64_t>(colSize * sizeof(float)),
                                                 static_cast<int64_t>(Ops::Base::GetVRegSize()));
    uint32_t outerLoopStride = colSize;
    uint32_t innerLoopStride = VL_FP32;
    __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
    __ubuf__ float* src = (__ubuf__ float*)srcTensor.GetPhyAddr();
    __ubuf__ float* mean = (__ubuf__ float*)meanTensor.GetPhyAddr();
    __ubuf__ float* rstd = (__ubuf__ float*)rstdTensor.GetPhyAddr();
    asc_vf_call<NormalizeVF>(dst, src, mean, rstd, outerLoopTimes, innerLoopTimes, outerLoopStride, innerLoopStride,
                             colSize);
}
} // namespace LogSoftmaxGradOps
#endif
