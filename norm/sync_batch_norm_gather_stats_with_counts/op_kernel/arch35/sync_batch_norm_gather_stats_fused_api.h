/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file sync_batch_norm_gather_stats_fused_api.h
 * @brief SyncBatchNormGatherStatsFused API definitions for arch35
 */

#ifndef SYNC_BATCH_NORM_GATHER_STATS_FUSED_API_H
#define SYNC_BATCH_NORM_GATHER_STATS_FUSED_API_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

namespace SyncBatchNormGatherStatsFused {
using namespace AscendC;

constexpr static int64_t BLOCK_SIZE = 32;
constexpr static int64_t VREG_SIZE = 256;
constexpr static int64_t VL_FP32 = VREG_SIZE / sizeof(float);

namespace Arith {
__aicore__ inline int64_t Min(int64_t a, int64_t b)
{
    return (a < b) ? a : b;
}

__aicore__ inline int64_t Max(int64_t a, int64_t b)
{
    return (a > b) ? a : b;
}

__aicore__ inline int64_t CeilDiv(int64_t dividend, int64_t divisor)
{
    if (divisor == 0) {
        return 0;
    }
    return (dividend + divisor - 1) / divisor;
}

__aicore__ inline int64_t FloorDiv(int64_t dividend, int64_t divisor)
{
    if (divisor == 0) {
        return 0;
    }
    return dividend / divisor;
}

__aicore__ inline int64_t Align(int64_t x, int64_t alignment)
{
    if (alignment <= 0) {
        return 0;
    }
    return CeilDiv(x, alignment) * alignment;
}
}

namespace DMA {

template <typename T>
__aicore__ inline void CopyIn1D(const LocalTensor<T>& dstTensor, const GlobalTensor<T>& srcTensor, const int64_t n)
{
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = n * sizeof(T);
    DataCopyPadExtParams<T> padParams;
    padParams.isPad = false;
    DataCopyPad(dstTensor, srcTensor, params, padParams);
}

template <typename T>
__aicore__ inline void CopyIn2D(
    const LocalTensor<T>& dstTensor, const GlobalTensor<T>& srcTensor, const int64_t rowSize, const int64_t colSize,
    const int64_t dstStride, const int64_t srcStride)
{
    DataCopyExtParams params;
    params.blockCount = rowSize;
    params.blockLen = colSize * sizeof(T);
    params.srcStride = srcStride * sizeof(T) - params.blockLen;
    params.dstStride = (dstStride * sizeof(T) -
                        Arith::Align(static_cast<int64_t>(params.blockLen), static_cast<int64_t>(BLOCK_SIZE))) /
                       BLOCK_SIZE;
    DataCopyPadExtParams<T> padParams;
    padParams.isPad = false;
    DataCopyPad(dstTensor, srcTensor, params, padParams);
}

template <typename T>
__aicore__ inline void CopyOut1D(const GlobalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor, const int64_t n)
{
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = n * sizeof(T);
    DataCopyPad(dstTensor, srcTensor, params);
}

template <typename T>
__aicore__ inline void CopyOut2D(
    const GlobalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor, const int64_t rowSize, const int64_t colSize,
    const int64_t dstStride, const int64_t srcStride)
{
    DataCopyExtParams params;
    params.blockCount = rowSize;
    params.blockLen = colSize * sizeof(T);
    params.dstStride = dstStride * sizeof(T) - params.blockLen;
    params.srcStride = (srcStride * sizeof(T) -
                        Arith::Align(static_cast<int64_t>(params.blockLen), static_cast<int64_t>(BLOCK_SIZE))) /
                       BLOCK_SIZE;
    DataCopyPad(dstTensor, srcTensor, params);
}
}

namespace CalcOp {

constexpr static AscendC::MicroAPI::CastTrait castTraitB162B32 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::MicroAPI::RoundMode::UNKNOWN,
};

constexpr static AscendC::MicroAPI::CastTrait castTraitB322B16 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::MicroAPI::RoundMode::CAST_RINT,
};

template <typename T>
__aicore__ inline void CastToFp32From(
    const LocalTensor<float>& dstTensor, const LocalTensor<T>& srcTensor, const int64_t count)
{
    if constexpr (IsSameType<T, float>::value) {
        DataCopy(dstTensor, srcTensor, Arith::Align(count, VL_FP32));
    } else {
        __local_mem__ float* dst = (__local_mem__ float*)dstTensor.GetPhyAddr();
        __local_mem__ T* src = (__local_mem__ T*)srcTensor.GetPhyAddr();
        uint16_t loopTimes = Arith::CeilDiv(count, VL_FP32);
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<float> fp32Reg;
            AscendC::MicroAPI::RegTensor<T> b16Reg;
            AscendC::MicroAPI::MaskReg pMask;
            uint32_t sreg = static_cast<uint32_t>(count);
            for (uint16_t i = 0; i < loopTimes; ++i) {
                pMask = AscendC::MicroAPI::UpdateMask<float>(sreg);
                DataCopy<T, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
                    b16Reg, (__local_mem__ T*)src + i * VL_FP32);
                Cast<float, T, castTraitB162B32>(fp32Reg, b16Reg, pMask);
                DataCopy((__local_mem__ float*)dst + i * VL_FP32, fp32Reg, pMask);
                sreg -= VL_FP32;
            }
        }
    }
}

template <typename T>
__aicore__ inline void CastFromFp32(
    const LocalTensor<T>& dstTensor, const LocalTensor<float>& srcTensor, const int64_t count)
{
    if constexpr (IsSameType<T, float>::value) {
        DataCopy(dstTensor, srcTensor, Arith::Align(count, VL_FP32));
    } else {
        __local_mem__ T* dst = (__local_mem__ T*)dstTensor.GetPhyAddr();
        __local_mem__ float* src = (__local_mem__ float*)srcTensor.GetPhyAddr();
        uint16_t loopTimes = Arith::CeilDiv(count, VL_FP32);
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<float> fp32Reg;
            AscendC::MicroAPI::RegTensor<T> b16Reg;
            AscendC::MicroAPI::MaskReg pMask;
            uint32_t sreg = static_cast<uint32_t>(count);
            for (uint16_t i = 0; i < loopTimes; ++i) {
                pMask = AscendC::MicroAPI::UpdateMask<float>(sreg);
                DataCopy(fp32Reg, (__local_mem__ float*)src + i * VL_FP32);
                Cast<T, float, castTraitB322B16>(b16Reg, fp32Reg, pMask);
                DataCopy<T, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
                    (__local_mem__ T*)dst + i * VL_FP32, b16Reg, pMask);
                sreg -= VL_FP32;
            }
        }
    }
}

__aicore__ inline void VectorAdd(
    const LocalTensor<float>& dstTensor, const LocalTensor<float>& src0Tensor, const LocalTensor<float>& src1Tensor,
    const int64_t count)
{
    if (count <= 0) {
        return;
    }
    uint16_t loopTimes = Arith::CeilDiv(count, VL_FP32);
    __VEC_SCOPE__
    {
        __local_mem__ float* dst = (__local_mem__ float*)dstTensor.GetPhyAddr();
        __local_mem__ float* src0 = (__local_mem__ float*)src0Tensor.GetPhyAddr();
        __local_mem__ float* src1 = (__local_mem__ float*)src1Tensor.GetPhyAddr();
        uint32_t sreg = static_cast<uint32_t>(count);
        AscendC::MicroAPI::RegTensor<float> aReg, bReg, cReg;
        AscendC::MicroAPI::MaskReg pMask;
        for (uint16_t i = 0; i < loopTimes; ++i) {
            pMask = AscendC::MicroAPI::UpdateMask<float>(sreg);
            DataCopy(aReg, (__local_mem__ float*)src0 + i * VL_FP32);
            DataCopy(bReg, (__local_mem__ float*)src1 + i * VL_FP32);
            Add<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
            DataCopy((__local_mem__ float*)dst + i * VL_FP32, cReg, pMask);
            sreg -= VL_FP32;
        }
    }
}

__aicore__ inline void VectorMul(
    const LocalTensor<float>& dstTensor, const LocalTensor<float>& src0Tensor, const LocalTensor<float>& src1Tensor,
    const int64_t count)
{
    if (count <= 0) {
        return;
    }
    uint16_t loopTimes = Arith::CeilDiv(count, VL_FP32);
    __VEC_SCOPE__
    {
        __local_mem__ float* dst = (__local_mem__ float*)dstTensor.GetPhyAddr();
        __local_mem__ float* src0 = (__local_mem__ float*)src0Tensor.GetPhyAddr();
        __local_mem__ float* src1 = (__local_mem__ float*)src1Tensor.GetPhyAddr();
        uint32_t sreg = static_cast<uint32_t>(count);
        AscendC::MicroAPI::RegTensor<float> aReg, bReg, cReg;
        AscendC::MicroAPI::MaskReg pMask;
        for (uint16_t i = 0; i < loopTimes; ++i) {
            pMask = AscendC::MicroAPI::UpdateMask<float>(sreg);
            DataCopy(aReg, (__local_mem__ float*)src0 + i * VL_FP32);
            DataCopy(bReg, (__local_mem__ float*)src1 + i * VL_FP32);
            Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
            DataCopy((__local_mem__ float*)dst + i * VL_FP32, cReg, pMask);
            sreg -= VL_FP32;
        }
    }
}

__aicore__ inline void VectorSub(
    const LocalTensor<float>& dstTensor, const LocalTensor<float>& src0Tensor, const LocalTensor<float>& src1Tensor,
    const int64_t count)
{
    if (count <= 0) {
        return;
    }
    uint16_t loopTimes = Arith::CeilDiv(count, VL_FP32);
    __VEC_SCOPE__
    {
        __local_mem__ float* dst = (__local_mem__ float*)dstTensor.GetPhyAddr();
        __local_mem__ float* src0 = (__local_mem__ float*)src0Tensor.GetPhyAddr();
        __local_mem__ float* src1 = (__local_mem__ float*)src1Tensor.GetPhyAddr();
        uint32_t sreg = static_cast<uint32_t>(count);
        AscendC::MicroAPI::RegTensor<float> aReg, bReg, cReg;
        AscendC::MicroAPI::MaskReg pMask;
        for (uint16_t i = 0; i < loopTimes; ++i) {
            pMask = AscendC::MicroAPI::UpdateMask<float>(sreg);
            DataCopy(aReg, (__local_mem__ float*)src0 + i * VL_FP32);
            DataCopy(bReg, (__local_mem__ float*)src1 + i * VL_FP32);
            Sub<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
            DataCopy((__local_mem__ float*)dst + i * VL_FP32, cReg, pMask);
            sreg -= VL_FP32;
        }
    }
}

__aicore__ inline void VectorMuls(
    const LocalTensor<float>& dstTensor, const LocalTensor<float>& srcTensor, const float scalar, const int64_t count)
{
    if (count <= 0) {
        return;
    }
    uint16_t loopTimes = Arith::CeilDiv(count, VL_FP32);
    __VEC_SCOPE__
    {
        __local_mem__ float* dst = (__local_mem__ float*)dstTensor.GetPhyAddr();
        __local_mem__ float* src = (__local_mem__ float*)srcTensor.GetPhyAddr();
        uint32_t sreg = static_cast<uint32_t>(count);
        AscendC::MicroAPI::RegTensor<float> aReg, cReg;
        AscendC::MicroAPI::MaskReg pMask;
        for (uint16_t i = 0; i < loopTimes; ++i) {
            pMask = AscendC::MicroAPI::UpdateMask<float>(sreg);
            DataCopy(aReg, (__local_mem__ float*)src + i * VL_FP32);
            Muls<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(cReg, aReg, scalar, pMask);
            DataCopy((__local_mem__ float*)dst + i * VL_FP32, cReg, pMask);
            sreg -= VL_FP32;
        }
    }
}

__aicore__ inline void VectorDiv(
    const LocalTensor<float>& dstTensor, const LocalTensor<float>& src0Tensor, const LocalTensor<float>& src1Tensor,
    const int64_t count)
{
    if (count <= 0) {
        return;
    }
    uint16_t loopTimes = Arith::CeilDiv(count, VL_FP32);
    __VEC_SCOPE__
    {
        __local_mem__ float* dst = (__local_mem__ float*)dstTensor.GetPhyAddr();
        __local_mem__ float* src0 = (__local_mem__ float*)src0Tensor.GetPhyAddr();
        __local_mem__ float* src1 = (__local_mem__ float*)src1Tensor.GetPhyAddr();
        uint32_t sreg = static_cast<uint32_t>(count);
        AscendC::MicroAPI::RegTensor<float> aReg, bReg, cReg;
        AscendC::MicroAPI::MaskReg pMask;
        for (uint16_t i = 0; i < loopTimes; ++i) {
            pMask = AscendC::MicroAPI::UpdateMask<float>(sreg);
            DataCopy(aReg, (__local_mem__ float*)src0 + i * VL_FP32);
            DataCopy(bReg, (__local_mem__ float*)src1 + i * VL_FP32);
            Div<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
            DataCopy((__local_mem__ float*)dst + i * VL_FP32, cReg, pMask);
            sreg -= VL_FP32;
        }
    }
}

__aicore__ inline void VectorSqrt(
    const LocalTensor<float>& dstTensor, const LocalTensor<float>& srcTensor, const int64_t count)
{
    if (count <= 0) {
        return;
    }
    uint16_t loopTimes = Arith::CeilDiv(count, VL_FP32);
    __VEC_SCOPE__
    {
        __local_mem__ float* dst = (__local_mem__ float*)dstTensor.GetPhyAddr();
        __local_mem__ float* src = (__local_mem__ float*)srcTensor.GetPhyAddr();
        uint32_t sreg = static_cast<uint32_t>(count);
        AscendC::MicroAPI::RegTensor<float> aReg, cReg;
        AscendC::MicroAPI::MaskReg pMask;
        for (uint16_t i = 0; i < loopTimes; ++i) {
            pMask = AscendC::MicroAPI::UpdateMask<float>(sreg);
            DataCopy(aReg, (__local_mem__ float*)src + i * VL_FP32);
            Sqrt<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(cReg, aReg, pMask);
            DataCopy((__local_mem__ float*)dst + i * VL_FP32, cReg, pMask);
            sreg -= VL_FP32;
        }
    }
}

__aicore__ inline void ReduceSumScalar(
    float& result, const LocalTensor<float>& srcTensor, const int64_t count)
{
    if (count <= 0) {
        result = 0.0f;
        return;
    }
    uint16_t loopTimes = Arith::CeilDiv(count, VL_FP32);
    __VEC_SCOPE__
    {
        __local_mem__ float* src = (__local_mem__ float*)srcTensor.GetPhyAddr();
        uint32_t sreg = static_cast<uint32_t>(count);
        AscendC::MicroAPI::RegTensor<float> aReg, sumReg;
        AscendC::MicroAPI::MaskReg pMask;
        float localSum = 0.0f;
        for (uint16_t i = 0; i < loopTimes; ++i) {
            pMask = AscendC::MicroAPI::UpdateMask<float>(sreg);
            DataCopy(aReg, (__local_mem__ float*)src + i * VL_FP32);
            ReduceSum<float>(sumReg, aReg, pMask);
            localSum += sumReg.GetValue(0);
            sreg -= VL_FP32;
        }
        result = localSum;
    }
}

__aicore__ inline void BroadcastScalarToTensor(
    const LocalTensor<float>& dstTensor, const float value, const int64_t count)
{
    if (count <= 0) {
        return;
    }
    Duplicate(dstTensor, value, Arith::Align(count, VL_FP32));
}

}

}

#endif