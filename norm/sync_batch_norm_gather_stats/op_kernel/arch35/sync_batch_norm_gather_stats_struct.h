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
 * \file sync_batch_norm_gather_stats_struct.h
 * \brief
 */
#ifndef __SYNC_BATCH_NORM_GATHER_STATS_STRUCT__
#define __SYNC_BATCH_NORM_GATHER_STATS_STRUCT__

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"

namespace SyncBatchNormGatherStats {
constexpr static uint16_t VECTOR_LENGTH = platform::GetVRegSize();
constexpr static uint16_t VL_FP32 = VECTOR_LENGTH / sizeof(float);
constexpr static uint16_t VL_INT64 = VECTOR_LENGTH / sizeof(int64_t);
constexpr static int16_t DOUBLE_BUFFER = 2;
constexpr static int16_t TRIPLE_BUFFER = 3;
constexpr static int16_t BLOCK_SIZE = platform::GetUbBlockSize();
constexpr static int16_t BS_INT64 = BLOCK_SIZE / sizeof(int64_t);

constexpr static AscendC::Reg::CastTrait castTraitB162B32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr static AscendC::Reg::CastTrait castTraitB32B16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr static AscendC::Reg::CastTrait castTraitB32B64 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
};
} // namespace SyncBatchNormGatherStats

namespace SyncBatchNormGatherStats {
using namespace AscendC;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::LoadDist;
using AscendC::Reg::MaskReg;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;

// ---------------------------------------------------------------------------
// __simd_callee__ helpers：dtype 自适应 Load/Store（仅被本文件 VF 体内调用）。
// 原为两个实现类各自的 private 成员函数（两份定义完全一致），调用点全部位于
// ---------------------------------------------------------------------------

// SyncBatchNormGatherStatsNNotFullLoad<T>::LoadTensorForDtypeT
template <typename T>
__simd_callee__ inline void LoadTensorForDtypeT(RegTensor<float>& dst, __ubuf__ T* src, MaskReg& preg)
{
    if constexpr (IsSameType<T, float>::value) {
        LoadAlign<float, LoadDist::DIST_NORM>(dst, (__ubuf__ float*)src);
    } else { // fp16、bf16
        RegTensor<T> xFp16;
        LoadAlign<T, LoadDist::DIST_UNPACK_B16>(xFp16, ((__ubuf__ T*)src));
        Cast<float, T, castTraitB162B32>(dst, xFp16, preg);
    }
}

// SyncBatchNormGatherStatsNNotFullLoad<T>::StoreTensorForDtypeT
template <typename T>
__simd_callee__ inline void StoreTensorForDtypeT(__ubuf__ T* dst, RegTensor<float>& src, MaskReg& preg)
{
    if constexpr (IsSameType<T, float>::value) {
        StoreAlign<T, AscendC::Reg::StoreDist::DIST_NORM>(dst, src, preg);
    } else {
        AscendC::Reg::RegTensor<T> xFp16;
        Cast<T, float, castTraitB32B16>(xFp16, src, preg);
        StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst, xFp16, preg);
    }
}

// ---------------------------------------------------------------------------
// 计数处理：int32 -> int64 cast / fold
// ---------------------------------------------------------------------------

__simd_vf__ inline void CastCount1ComputeVF(__ubuf__ int64_t* dst, __ubuf__ int32_t* src, int32_t num)
{
    RegTensor<int32_t> srcReg;
    RegTensor<int64_t> dstReg;
    MaskReg mask;
    uint16_t castTimes = (num + VL_INT64 - 1) / VL_INT64; // CeilDivision(num, VL_INT64) 等价展开
    uint32_t width = num;

    for (uint16_t i = 0; i < castTimes; i++) {
        mask = UpdateMask<int64_t>(width);
        auto srcAddr = src + i * VL_INT64;
        auto dstAddr = dst + i * VL_INT64;
        LoadAlign<int32_t, LoadDist::DIST_UNPACK_B32>(srcReg, srcAddr);
        Cast<int64_t, int32_t, castTraitB32B64>(dstReg, srcReg, mask);
        StoreAlign<int64_t, StoreDist::DIST_NORM>(dstAddr, dstReg, mask);
    }
}

__simd_vf__ inline void FoldCountComputeVF(__ubuf__ int64_t* src1, __ubuf__ int32_t* src2, int32_t num)
{
    RegTensor<int64_t> src1Reg;
    RegTensor<int32_t> src2Reg;
    RegTensor<int64_t> tempReg;
    MaskReg mask;
    uint16_t foldTimes = (num + VL_INT64 - 1) / VL_INT64; // CeilDivision(num, VL_INT64) 等价展开
    uint32_t width = num;

    for (uint16_t i = 0; i < foldTimes; i++) {
        mask = UpdateMask<int64_t>(width);
        auto src1Addr = src1 + i * VL_INT64;
        auto src2Addr = src2 + i * VL_INT64;
        LoadAlign<int64_t, LoadDist::DIST_NORM>(src1Reg, src1Addr);
        LoadAlign<int32_t, LoadDist::DIST_UNPACK_B32>(src2Reg, src2Addr);
        Cast<int64_t, int32_t, castTraitB32B64>(tempReg, src2Reg, mask);
        Add(src1Reg, src1Reg, tempReg, mask);
        StoreAlign<int64_t, StoreDist::DIST_NORM>(src1Addr, src1Reg, mask);
    }
}

template <typename U>
__simd_vf__ inline void UpdateCacheComputeVF(__ubuf__ U* dst, __ubuf__ U* cache, __ubuf__ U* src,
                                             uint16_t outerLoopTimes, uint16_t innerLoopTimes, uint32_t outerLoopStride,
                                             uint32_t innerLoopStride, int64_t count)
{
    uint32_t sreg = static_cast<uint32_t>(count);
    RegTensor<U> aReg, bReg;
    MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        pMask = UpdateMask<U>(sreg);
        LoadAlign(aReg, (__ubuf__ U*)src + static_cast<uint32_t>(i * outerLoopStride));
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            LoadAlign(bReg, (__ubuf__ U*)dst + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride));
            Add<U, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
        }
        StoreAlign((__ubuf__ U*)cache + static_cast<uint32_t>(i * outerLoopStride), aReg, pMask);
    }
}

// ---------------------------------------------------------------------------
// Sum/SquareSum 处理：B16 -> B32 cast / fold
// ---------------------------------------------------------------------------

template <typename T>
__simd_vf__ inline void CastSum1ComputeVF(__ubuf__ float* dst, __ubuf__ T* src, int32_t num)
{
    RegTensor<T> srcReg;
    RegTensor<float> dstReg;
    MaskReg mask;
    uint16_t castTimes = (num + VL_FP32 - 1) / VL_FP32; // CeilDivision(num, VL_FP32) 等价展开
    uint32_t width = num;

    for (uint16_t i = 0; i < castTimes; i++) {
        mask = UpdateMask<float>(width);
        auto srcAddr = src + i * VL_FP32;
        auto dstAddr = dst + i * VL_FP32;
        LoadAlign<T, LoadDist::DIST_UNPACK_B16>(srcReg, srcAddr);
        Cast<float, T, castTraitB162B32>(dstReg, srcReg, mask);
        StoreAlign<float, StoreDist::DIST_NORM>(dstAddr, dstReg, mask);
    }
}

template <typename T>
__simd_vf__ inline void FoldSumSquareComputeVF(__ubuf__ float* src1, __ubuf__ T* src2, int32_t num)
{
    RegTensor<float> src1Reg;
    RegTensor<T> src2Reg;
    RegTensor<float> tempReg;
    MaskReg mask;
    uint16_t foldTimes = (num + VL_FP32 - 1) / VL_FP32; // CeilDivision(num, VL_FP32) 等价展开
    uint32_t width = num;

    for (uint16_t i = 0; i < foldTimes; i++) {
        mask = UpdateMask<float>(width);
        auto src1Addr = src1 + i * VL_FP32;
        auto src2Addr = src2 + i * VL_FP32;
        LoadAlign<float, LoadDist::DIST_NORM>(src1Reg, src1Addr);
        if constexpr (std::is_same<T, float>::value) {
            LoadAlign<float, LoadDist::DIST_NORM>(src2Reg, src2Addr);
            Add(src1Reg, src1Reg, src2Reg, mask);
        } else {
            LoadAlign<T, LoadDist::DIST_UNPACK_B16>(src2Reg, src2Addr);
            Cast<float, T, castTraitB162B32>(tempReg, src2Reg, mask);
            Add(src1Reg, src1Reg, tempReg, mask);
        }
        StoreAlign<float, StoreDist::DIST_NORM>(src1Addr, src1Reg, mask);
    }
}

// ---------------------------------------------------------------------------
// BatchNorm 统计输出（NFullLoad / NNotFullLoad 共用，原两份实现完全一致）
// ---------------------------------------------------------------------------

// ops::CeilDiv 在 VF 体内展开为等价算术）
template <typename T>
__simd_vf__ inline void NFullLoadBatchNormComputeVF(float momentum, float eps, int64_t currentCNum,
                                                    int64_t int64CountAll, __ubuf__ float* sumAllLocal,
                                                    __ubuf__ float* squareSumAllLocal, __ubuf__ T* runningMeanLocal,
                                                    __ubuf__ T* runningVarLocal, __ubuf__ T* batchMeanLocal,
                                                    __ubuf__ T* batchVarLocal, __ubuf__ T* runningMeanOutLocal,
                                                    __ubuf__ T* runningVarOutLocal)
{
    float float32CountAll = static_cast<float>(int64CountAll);
    float reciCountAll = float(1.0) / float32CountAll;
    float invCountAllMom = float32CountAll / (float32CountAll - 1) * momentum;
    float oneSubMomentum = float(1.0) - momentum;
    // ops::CeilDiv(currentCNum, static_cast<int64_t>(VL_FP32)) 等价展开（分母非零）
    uint16_t cLoopCount = static_cast<uint16_t>((currentCNum + static_cast<int64_t>(VL_FP32) - 1) /
                                                static_cast<int64_t>(VL_FP32));
    uint32_t sreg = currentCNum;

    RegTensor<float> sumAll;
    RegTensor<float> squareSum;
    RegTensor<float> runningMean;
    RegTensor<float> runningVar;

    MaskReg pregLoop;

    for (uint16_t cIndex = 0; cIndex < cLoopCount; cIndex++) {
        pregLoop = UpdateMask<float>(sreg);
        LoadAlign<float, LoadDist::DIST_NORM>(sumAll, sumAllLocal + cIndex * VL_FP32);
        Muls(sumAll, sumAll, reciCountAll, pregLoop);
        StoreTensorForDtypeT(batchMeanLocal + cIndex * VL_FP32, sumAll, pregLoop);
        Mul(runningVar, sumAll, sumAll, pregLoop);
        LoadTensorForDtypeT(runningMean, runningMeanLocal + cIndex * VL_FP32, pregLoop);
        Muls(sumAll, sumAll, momentum, pregLoop);
        Muls(runningMean, runningMean, oneSubMomentum, pregLoop);
        Add(runningMean, runningMean, sumAll, pregLoop);
        StoreTensorForDtypeT(runningMeanOutLocal + cIndex * VL_FP32, runningMean, pregLoop);
        LoadAlign<float, LoadDist::DIST_NORM>(squareSum, squareSumAllLocal + cIndex * VL_FP32);
        Muls(squareSum, squareSum, reciCountAll, pregLoop);
        Sub(runningVar, squareSum, runningVar, pregLoop);
        Adds(sumAll, runningVar, eps, pregLoop);
        Sqrt(sumAll, sumAll, pregLoop);
        Duplicate(squareSum, float(1.0), pregLoop);
        Div(sumAll, squareSum, sumAll, pregLoop);
        StoreTensorForDtypeT(batchVarLocal + cIndex * VL_FP32, sumAll, pregLoop);
        Muls(runningVar, runningVar, invCountAllMom, pregLoop);
        LoadTensorForDtypeT(squareSum, runningVarLocal + cIndex * VL_FP32, pregLoop);
        Muls(squareSum, squareSum, oneSubMomentum, pregLoop);
        Add(runningVar, runningVar, squareSum, pregLoop);
        StoreTensorForDtypeT(runningVarOutLocal + cIndex * VL_FP32, runningVar, pregLoop);
    }
}

} // namespace SyncBatchNormGatherStats

#endif
