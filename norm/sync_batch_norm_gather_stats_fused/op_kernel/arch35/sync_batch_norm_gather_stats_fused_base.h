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
 * @file sync_batch_norm_gather_stats_fused_base.h
 * @brief SyncBatchNormGatherStatsFused base class for arch35
 */

#ifndef SYNC_BATCH_NORM_GATHER_STATS_FUSED_BASE_H
#define SYNC_BATCH_NORM_GATHER_STATS_FUSED_BASE_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "sync_batch_norm_gather_stats_fused_api.h"

namespace SyncBatchNormGatherStatsFused {
using namespace AscendC;
using namespace Arith;
using namespace DMA;
using namespace CalcOp;

class SyncBatchNormGatherStatsFusedBase {
public:
    __aicore__ inline SyncBatchNormGatherStatsFusedBase() : pipe_(nullptr) {};

protected:
    __aicore__ inline static int64_t FindNearestPower2(const int64_t value);
    __aicore__ inline static int64_t GetCacheID(const int64_t idx);

public:
    template <typename T>
    __aicore__ inline static void CastToFp32From(
        const LocalTensor<float>& dstTensor, const LocalTensor<T>& srcTensor, const int64_t count);
    
    template <typename T>
    __aicore__ inline static void CastFromFp32(
        const LocalTensor<T>& dstTensor, const LocalTensor<float>& srcTensor, const int64_t count);
    
    template <typename T>
    __aicore__ inline static void CopyIn(
        const LocalTensor<T>& dstTensor, const GlobalTensor<T>& srcTensor, const int64_t rowSize, const int64_t colSize,
        const int64_t dstStride, const int64_t srcStride);
    
    template <typename T>
    __aicore__ inline static void CopyIn(
        const LocalTensor<T>& dstTensor, const GlobalTensor<T>& srcTensor, const int64_t rowSize);
    
    template <typename T>
    __aicore__ inline static void CopyOut(
        const GlobalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor, const int64_t rowSize);
    
    template <typename T>
    __aicore__ inline static void CopyOut(
        const GlobalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor, const int64_t rowSize, const int64_t colSize,
        const int64_t dstStride, const int64_t srcStride);
    
    __aicore__ inline static void CopyUB2UB(
        const LocalTensor<float>& dstTensor, const LocalTensor<float>& srcTensor, const int64_t count);
    
    template <typename T>
    __aicore__ inline static void CopyUB2UBWithCast(
        const LocalTensor<T>& dstTensor, const LocalTensor<float>& srcTensor, const int64_t count);
    
    __aicore__ inline static void VectorAdd(
        const LocalTensor<float>& dstTensor, const LocalTensor<float>& src0Tensor, const LocalTensor<float>& src1Tensor,
        const int64_t count);
    
    __aicore__ inline static void VectorMul(
        const LocalTensor<float>& dstTensor, const LocalTensor<float>& src0Tensor, const LocalTensor<float>& src1Tensor,
        const int64_t count);
    
    __aicore__ inline static void VectorSub(
        const LocalTensor<float>& dstTensor, const LocalTensor<float>& src0Tensor, const LocalTensor<float>& src1Tensor,
        const int64_t count);
    
    __aicore__ inline static void VectorDiv(
        const LocalTensor<float>& dstTensor, const LocalTensor<float>& src0Tensor, const LocalTensor<float>& src1Tensor,
        const int64_t count);
    
    __aicore__ inline static void VectorMuls(
        const LocalTensor<float>& dstTensor, const LocalTensor<float>& srcTensor, const float scalar, const int64_t count);
    
    __aicore__ inline static void VectorSqrt(
        const LocalTensor<float>& dstTensor, const LocalTensor<float>& srcTensor, const int64_t count);
    
    __aicore__ inline static void ReduceSumScalar(
        float& result, const LocalTensor<float>& srcTensor, const int64_t count);
    
    __aicore__ inline static void BroadcastScalarToTensor(
        const LocalTensor<float>& dstTensor, const float value, const int64_t count);

protected:
    TPipe* pipe_;
};

__aicore__ inline int64_t SyncBatchNormGatherStatsFusedBase::FindNearestPower2(const int64_t value)
{
    constexpr static int64_t CONST_ZERO = 0;
    constexpr static int64_t CONST_ONE = 1;
    constexpr static int64_t CONST_TWO = 2;
    constexpr static int64_t CONST_FOUR = 4;
    constexpr static int64_t CONST_SIXTY_THREE = 63;
    if (value <= CONST_ONE) {
        return CONST_ZERO;
    } else if (value <= CONST_TWO) {
        return CONST_ONE;
    } else if (value <= CONST_FOUR) {
        return CONST_TWO;
    } else {
        const int64_t num = value - CONST_ONE;
        const int64_t pow = CONST_SIXTY_THREE - ScalarCountLeadingZero(num);
        return (CONST_ONE << pow);
    }
}

__aicore__ inline int64_t SyncBatchNormGatherStatsFusedBase::GetCacheID(const int64_t idx)
{
    constexpr static int64_t CONST_ONE = 1;
    return ScalarGetCountOfValue<1>(idx ^ (idx + CONST_ONE)) - CONST_ONE;
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsFusedBase::CastToFp32From(
    const LocalTensor<float>& dstTensor, const LocalTensor<T>& srcTensor, const int64_t count)
{
    CalcOp::CastToFp32From<T>(dstTensor, srcTensor, count);
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsFusedBase::CastFromFp32(
    const LocalTensor<T>& dstTensor, const LocalTensor<float>& srcTensor, const int64_t count)
{
    CalcOp::CastFromFp32<T>(dstTensor, srcTensor, count);
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsFusedBase::CopyIn(
    const LocalTensor<T>& dstTensor, const GlobalTensor<T>& srcTensor, const int64_t rowSize, const int64_t colSize,
    const int64_t dstStride, const int64_t srcStride)
{
    DMA::CopyIn2D<T>(dstTensor, srcTensor, rowSize, colSize, dstStride, srcStride);
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsFusedBase::CopyIn(
    const LocalTensor<T>& dstTensor, const GlobalTensor<T>& srcTensor, const int64_t rowSize)
{
    DMA::CopyIn1D<T>(dstTensor, srcTensor, rowSize);
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsFusedBase::CopyOut(
    const GlobalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor, const int64_t rowSize)
{
    DMA::CopyOut1D<T>(dstTensor, srcTensor, rowSize);
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsFusedBase::CopyOut(
    const GlobalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor, const int64_t rowSize, const int64_t colSize,
    const int64_t dstStride, const int64_t srcStride)
{
    DMA::CopyOut2D<T>(dstTensor, srcTensor, rowSize, colSize, dstStride, srcStride);
}

__aicore__ inline void SyncBatchNormGatherStatsFusedBase::CopyUB2UB(
    const LocalTensor<float>& dstTensor, const LocalTensor<float>& srcTensor, const int64_t count)
{
    DataCopy(dstTensor, srcTensor, Align(static_cast<int64_t>(count), static_cast<int64_t>(VL_FP32)));
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsFusedBase::CopyUB2UBWithCast(
    const LocalTensor<T>& dstTensor, const LocalTensor<float>& srcTensor, const int64_t count)
{
    if constexpr (IsSameType<T, float>::value) {
        CopyUB2UB(dstTensor, srcTensor, count);
    } else {
        CalcOp::CastFromFp32<T>(dstTensor, srcTensor, count);
    }
}

__aicore__ inline void SyncBatchNormGatherStatsFusedBase::VectorAdd(
    const LocalTensor<float>& dstTensor, const LocalTensor<float>& src0Tensor, const LocalTensor<float>& src1Tensor,
    const int64_t count)
{
    CalcOp::VectorAdd(dstTensor, src0Tensor, src1Tensor, count);
}

__aicore__ inline void SyncBatchNormGatherStatsFusedBase::VectorMul(
    const LocalTensor<float>& dstTensor, const LocalTensor<float>& src0Tensor, const LocalTensor<float>& src1Tensor,
    const int64_t count)
{
    CalcOp::VectorMul(dstTensor, src0Tensor, src1Tensor, count);
}

__aicore__ inline void SyncBatchNormGatherStatsFusedBase::VectorSub(
    const LocalTensor<float>& dstTensor, const LocalTensor<float>& src0Tensor, const LocalTensor<float>& src1Tensor,
    const int64_t count)
{
    CalcOp::VectorSub(dstTensor, src0Tensor, src1Tensor, count);
}

__aicore__ inline void SyncBatchNormGatherStatsFusedBase::VectorDiv(
    const LocalTensor<float>& dstTensor, const LocalTensor<float>& src0Tensor, const LocalTensor<float>& src1Tensor,
    const int64_t count)
{
    CalcOp::VectorDiv(dstTensor, src0Tensor, src1Tensor, count);
}

__aicore__ inline void SyncBatchNormGatherStatsFusedBase::VectorMuls(
    const LocalTensor<float>& dstTensor, const LocalTensor<float>& srcTensor, const float scalar, const int64_t count)
{
    CalcOp::VectorMuls(dstTensor, srcTensor, scalar, count);
}

__aicore__ inline void SyncBatchNormGatherStatsFusedBase::VectorSqrt(
    const LocalTensor<float>& dstTensor, const LocalTensor<float>& srcTensor, const int64_t count)
{
    CalcOp::VectorSqrt(dstTensor, srcTensor, count);
}

__aicore__ inline void SyncBatchNormGatherStatsFusedBase::ReduceSumScalar(
    float& result, const LocalTensor<float>& srcTensor, const int64_t count)
{
    CalcOp::ReduceSumScalar(result, srcTensor, count);
}

__aicore__ inline void SyncBatchNormGatherStatsFusedBase::BroadcastScalarToTensor(
    const LocalTensor<float>& dstTensor, const float value, const int64_t count)
{
    CalcOp::BroadcastScalarToTensor(dstTensor, value, count);
}

}

#endif