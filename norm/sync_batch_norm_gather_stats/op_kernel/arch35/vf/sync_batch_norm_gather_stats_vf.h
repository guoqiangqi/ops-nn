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
 * \file sync_batch_norm_gather_stats_vf.h
 * \brief Register-level vector functions (__simd_vf__) for
 * SyncBatchNormGatherStats on Ascend 950.
 *
 * These __simd_vf__ functions operate on UB addresses and scalar arguments.
 * GM transfers, queue management, and dispatch are handled by the caller.
 *
 * Note: VF 体内禁止调用 __aicore__ 标记的宿主函数（如
 * CeilDivision/ops::CeilDiv），
 * 块内此类循环次数计算已展开为等价算术（分母为非零常量，与 CeilDivision /
 * ops::CeilDiv 的 (num1 + num2 - 1) / num2 分支完全等价）。
 */

#ifndef ASCENDC_SYNC_BATCH_NORM_GATHER_STATS_VF_H_
#define ASCENDC_SYNC_BATCH_NORM_GATHER_STATS_VF_H_

#include "kernel_operator.h"
#include "../sync_batch_norm_gather_stats_struct.h"

namespace SyncBatchNormGatherStats {
using namespace AscendC;
using AscendC::Reg::Cast;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::LoadDist;
using AscendC::Reg::MaskReg;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;

// __simd_callee__ helpers：dtype 自适应 Load/Store（仅被本文件 VF 体内调用）。
// 原为两个实现类各自的 private 成员函数（两份定义完全一致），调用点全部位于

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

template <typename T>
__simd_callee__ inline void LoadTensorForDtypeTAddrReg(RegTensor<float>& dst, __ubuf__ T* src, MaskReg& preg,
                                                       AscendC::Reg::AddrReg& addr)
{
    if constexpr (IsSameType<T, float>::value) {
        LoadAlign<float, LoadDist::DIST_NORM>(dst, (__ubuf__ float*)src, addr);
    } else { // fp16、bf16
        RegTensor<T> xFp16;
        LoadAlign<T, LoadDist::DIST_UNPACK_B16>(xFp16, src, addr);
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

// 计数处理：int32 -> int64 cast / fold

// Sum/SquareSum 处理：B16 -> B32 cast / fold

// BatchNorm 统计输出（NFullLoad / NNotFullLoad 共用，原两份实现完全一致）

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
    // ops::CeilDiv(currentCNum, static_cast<int64_t>(VL_FP32))
    // 等价展开（分母非零）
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
        AscendC::Reg::AddrReg sumOff = AscendC::Reg::CreateAddrReg<float>(cIndex, VL_FP32);
        LoadAlign<float, LoadDist::DIST_NORM>(sumAll, sumAllLocal, sumOff);
        Muls(sumAll, sumAll, reciCountAll, pregLoop);
        StoreTensorForDtypeT(batchMeanLocal + static_cast<uint32_t>(cIndex * VL_FP32), sumAll, pregLoop);
        Mul(runningVar, sumAll, sumAll, pregLoop);
        LoadTensorForDtypeT(runningMean, runningMeanLocal + cIndex * VL_FP32, pregLoop);
        Muls(sumAll, sumAll, momentum, pregLoop);
        Muls(runningMean, runningMean, oneSubMomentum, pregLoop);
        Add(runningMean, runningMean, sumAll, pregLoop);
        StoreTensorForDtypeT(runningMeanOutLocal + static_cast<uint32_t>(cIndex * VL_FP32), runningMean, pregLoop);
        LoadAlign<float, LoadDist::DIST_NORM>(squareSum, squareSumAllLocal, sumOff);
        Muls(squareSum, squareSum, reciCountAll, pregLoop);
        Sub(runningVar, squareSum, runningVar, pregLoop);
        Adds(sumAll, runningVar, eps, pregLoop);
        Sqrt(sumAll, sumAll, pregLoop);
        Duplicate(squareSum, float(1.0), pregLoop);
        Div(sumAll, squareSum, sumAll, pregLoop);
        StoreTensorForDtypeT(batchVarLocal + static_cast<uint32_t>(cIndex * VL_FP32), sumAll, pregLoop);
        Muls(runningVar, runningVar, invCountAllMom, pregLoop);
        LoadTensorForDtypeT(squareSum, runningVarLocal + cIndex * VL_FP32, pregLoop);
        Muls(squareSum, squareSum, oneSubMomentum, pregLoop);
        Add(runningVar, runningVar, squareSum, pregLoop);
        StoreTensorForDtypeT(runningVarOutLocal + static_cast<uint32_t>(cIndex * VL_FP32), runningVar, pregLoop);
    }
}

} // namespace SyncBatchNormGatherStats

#endif // ASCENDC_SYNC_BATCH_NORM_GATHER_STATS_VF_H_
