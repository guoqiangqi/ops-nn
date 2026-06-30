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
 * \file layer_norm_v3_common.h
 * \brief
 */

#ifndef LAYER_NORM_V3_COMMON_H
#define LAYER_NORM_V3_COMMON_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "../../inc/platform.h"
#include "../../norm_common/reduce_common_regbase.h"

namespace LayerNormV3 {
using namespace AscendC;
using AscendC::MicroAPI::CreateMask;
using AscendC::MicroAPI::LoadDist;
using AscendC::MicroAPI::LocalMemBar;
using AscendC::MicroAPI::MaskPattern;
using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::MemType;
using AscendC::MicroAPI::RegTensor;
using AscendC::MicroAPI::StoreDist;
using AscendC::MicroAPI::UpdateMask;
using NormCommon::NormCommonRegbase::LoadRegForDtype;
using NormCommon::NormCommonRegbase::StoreRegForDtype;

constexpr static int64_t BLOCK_SIZE = 32;
constexpr static uint32_t FLOAT_BYTES = 4;
constexpr static int64_t MAX_STRIDE = 65535;
constexpr static int64_t DOUBLE_BUFFER = 2;
constexpr static int64_t LOOP_STRIDE_HIGH_SHIFT = 40;
constexpr static int64_t LOOP_HIGH_SHIFT = 21;
constexpr static uint32_t NUM_TWO = 2;
constexpr static float POS_INF = 3.40282366920938E+38;
constexpr static uint32_t VL_B32 = GetVecLen() / sizeof(float);
constexpr static float zero = 0.0f;
constexpr static uint32_t VL_B16 = GetVecLen() / sizeof(int16_t);
constexpr static uint32_t BLK_B32 = BLOCK_SIZE / sizeof(float);

constexpr static AscendC::MicroAPI::CastTrait castTraitB162B32 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr static AscendC::MicroAPI::CastTrait castTraitB322B16 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

template <typename T>
__aicore__ inline void CopyIn(const LocalTensor<T>& dstTensor, const GlobalTensor<T>& srcTensor, const int64_t rowSize)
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
__aicore__ inline void CopyOut(const GlobalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor, const int64_t rowSize)
{
    // CopyOut
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = rowSize * sizeof(T);
    DataCopyPad(dstTensor, srcTensor, params);
}

__aicore__ inline void WelfordInitialize(
    const LocalTensor<float>& mean, const LocalTensor<float>& variance, const int64_t elemCnt)
{
    constexpr static uint32_t VL_B32 = platform::GetVRegSize() / sizeof(float);
    uint16_t loopTimes = (elemCnt + VL_B32 - 1) / VL_B32;
    __VEC_SCOPE__
    {
        __local_mem__ float* meanPtr = (__local_mem__ float*)mean.GetPhyAddr();
        __local_mem__ float* variancePtr = (__local_mem__ float*)variance.GetPhyAddr();
        uint32_t count = static_cast<uint32_t>(elemCnt);
        MicroAPI::RegTensor<float> xReg;
        MicroAPI::MaskReg pMask;
        Duplicate(xReg, 0.0f);
        for (uint16_t i = 0; i < loopTimes; ++i) {
            pMask = MicroAPI::UpdateMask<float>(count);
            DataCopy(meanPtr + i * VL_B32, xReg, pMask);
            DataCopy(variancePtr + i * VL_B32, xReg, pMask);
        }
    }
}

template <typename T>
__aicore__ inline void ProcessWelfordUpdate(
    TQue<QuePosition::VECIN, 1>& inQueueX, const GlobalTensor<T>& xGm, const int64_t offset,
    const int64_t elemCnt, const int64_t tileLength, int64_t& welfordCount,
    const LocalTensor<float>& mean, const LocalTensor<float>& variance, const LocalTensor<uint8_t>& shared)
{
    welfordCount++;
    LocalTensor<T> xTensor = inQueueX.template AllocTensor<T>();
    CopyIn(xTensor, xGm[offset], elemCnt);
    inQueueX.EnQue(xTensor);
    xTensor = inQueueX.template DeQue<T>();

    WelfordUpdateParam para;
    para.rnLength = 1;
    para.abLength = tileLength;
    para.abComputeLength = elemCnt;
    para.nRec = 1.0f / static_cast<float>(welfordCount);
    WelfordUpdate<T, float, false>(mean, variance, mean, variance, xTensor, shared, para);

    inQueueX.FreeTensor(xTensor);
}

template <typename M>
__aicore__ inline void CastBatchMeanLastout(
    LocalTensor<float>& meanTensor, LocalTensor<float>& lastoutTensor, uint64_t currentANum)
{
    constexpr static uint32_t VL_F32 = VECTOR_REG_WIDTH / sizeof(float);
    constexpr static uint32_t VL_MEAN = VECTOR_REG_WIDTH / sizeof(M);

    __local_mem__ float* batchMeanInAddr = (__local_mem__ float*)meanTensor.GetPhyAddr();
    __local_mem__ float* batchLastoutInAddr = (__local_mem__ float*)lastoutTensor.GetPhyAddr();
    __local_mem__ M* batchMeanOutAddr = (__local_mem__ M*)meanTensor.GetPhyAddr();
    __local_mem__ M* batchLastoutOutAddr = (__local_mem__ M*)lastoutTensor.GetPhyAddr();

    uint32_t castCount = static_cast<uint32_t>(currentANum);
    uint16_t castLoops = static_cast<uint32_t>((castCount + VL_F32 - 1) / VL_F32);
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> input_mean;
        MicroAPI::RegTensor<float> input_lastout;
        MicroAPI::RegTensor<M> output_mean;
        MicroAPI::RegTensor<M> output_lastout;
        MicroAPI::MaskReg pregLoop;
        for (uint16_t i = 0; i < castLoops; i++) {
            pregLoop = MicroAPI::UpdateMask<float>(castCount);
            MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_NORM>(input_mean, batchMeanInAddr + VL_F32 * i);
            MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_NORM>(
                input_lastout, batchLastoutInAddr + VL_F32 * i);
            Cast<M, float, castTraitB322B16>(output_mean, input_mean, pregLoop);
            Cast<M, float, castTraitB322B16>(output_lastout, input_lastout, pregLoop);
            MicroAPI::DataCopy<M, MicroAPI::StoreDist::DIST_PACK_B32>(
                ((__local_mem__ M*)batchMeanOutAddr + i * VL_MEAN), output_mean, pregLoop);
            MicroAPI::DataCopy<M, MicroAPI::StoreDist::DIST_PACK_B32>(
                ((__local_mem__ M*)batchLastoutOutAddr + i * VL_MEAN), output_lastout, pregLoop);
        }
    }
}

template <typename M>
__aicore__ inline void CopyOutMeanRstd(TQue<QuePosition::VECOUT, 1>& meanQueue,
    TQue<QuePosition::VECOUT, 1>& rstdQueue, const GlobalTensor<M>& meanGm, const GlobalTensor<M>& rstdGm,
    LocalTensor<float>& meanOutUb, LocalTensor<float>& rstdOutUb, int64_t offset, int64_t currentANum);

template <typename M>
__aicore__ inline void RefreshCache(
    int64_t& cacheCount, int64_t& paramAddr,
    LocalTensor<float>& meanTensor, LocalTensor<float>& lastoutTensor,
    TQue<QuePosition::VECOUT, 1>& outQueueMean, TQue<QuePosition::VECOUT, 1>& outQueueLastout,
    const GlobalTensor<M>& meanGm, const GlobalTensor<M>& lastoutGm)
{
    CopyOutMeanRstd<M>(outQueueMean, outQueueLastout, meanGm, lastoutGm, meanTensor, lastoutTensor, paramAddr, cacheCount);
    paramAddr += cacheCount;
}

// ===== 从 welford / two_pass_perf 提取的公共函数（参数化成员与 tiling 字段） =====

// welford: ResetCache（welford.h / welford_multi_params.h 完全相同）
__aicore__ inline void WelfordResetCache(int64_t& cacheCount, LocalTensor<float>& meanTensor,
    LocalTensor<float>& lastoutTensor, TQue<QuePosition::VECOUT, 1>& outQueueMean,
    TQue<QuePosition::VECOUT, 1>& outQueueLastout)
{
    cacheCount = 0;
    meanTensor = outQueueMean.template AllocTensor<float>();
    lastoutTensor = outQueueLastout.template AllocTensor<float>();
}

// two_pass: CopyInX
template <typename T>
__aicore__ inline void CopyInX(TQue<QuePosition::VECIN, 1>& xQueue, const GlobalTensor<T>& xGm,
    int64_t offset, int64_t currentANum, int64_t r, int64_t rAlign)
{
    LocalTensor<T> xInUb = xQueue.AllocTensor<T>();
    DataCopyPadExtParams<T> dataCopyPadExtParams;
    dataCopyPadExtParams.isPad = (r != rAlign);
    dataCopyPadExtParams.leftPadding = 0;
    dataCopyPadExtParams.rightPadding = 0;
    dataCopyPadExtParams.paddingValue = 0;
    DataCopyExtParams copyInParams;
    copyInParams.blockCount = currentANum;
    copyInParams.blockLen = r * sizeof(T);
    copyInParams.srcStride = 0;
    copyInParams.dstStride = 0;
    DataCopyPad(xInUb, xGm[offset], copyInParams, dataCopyPadExtParams);
    xQueue.EnQue(xInUb);
}

// two_pass: CopyOutY
template <typename T>
__aicore__ inline void CopyOutY(TQue<QuePosition::VECOUT, 1>& yQueue, const GlobalTensor<T>& yGm,
    int64_t offset, int64_t currentANum, int64_t r)
{
    LocalTensor<T> yOutUb = yQueue.template DeQue<T>();
    DataCopyExtParams copyInParams;
    copyInParams.blockCount = currentANum;
    copyInParams.blockLen = r * sizeof(T);
    copyInParams.srcStride = 0;
    copyInParams.dstStride = 0;
    DataCopyPad(yGm[offset], yOutUb, copyInParams);
    yQueue.FreeTensor(yOutUb);
}

// two_pass: CastMeanRstd（meanOutUb / rstdOutUb 原地 float→M）
template <typename M>
__aicore__ inline void CastMeanRstd(LocalTensor<float>& meanOutUb, LocalTensor<float>& rstdOutUb, int64_t currentANum)
{
    __local_mem__ float* meanInAddr = (__local_mem__ float*)meanOutUb.GetPhyAddr();
    __local_mem__ float* rstdInAddr = (__local_mem__ float*)rstdOutUb.GetPhyAddr();
    __local_mem__ M* meanOutAddr = (__local_mem__ M*)meanOutUb.GetPhyAddr();
    __local_mem__ M* rstdOutAddr = (__local_mem__ M*)rstdOutUb.GetPhyAddr();

    uint32_t castCount = static_cast<uint32_t>(currentANum);
    uint16_t castLoops = static_cast<uint32_t>((castCount + VL_B32 - 1) / VL_B32);
    __VEC_SCOPE__
    {
        RegTensor<float> input_mean;
        RegTensor<float> input_rstd;
        RegTensor<M> output_mean;
        RegTensor<M> output_rstd;
        MicroAPI::MaskReg pregLoop;
        for (uint16_t i = 0; i < castLoops; i++) {
            pregLoop = MicroAPI::UpdateMask<float>(castCount);
            MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_NORM>(input_mean, meanInAddr + VL_B32 * i);
            MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_NORM>(input_rstd, rstdInAddr + VL_B32 * i);
            Cast<M, float, castTraitB322B16>(output_mean, input_mean, pregLoop);
            Cast<M, float, castTraitB322B16>(output_rstd, input_rstd, pregLoop);
            DataCopy<M, StoreDist::DIST_PACK_B32>(
                ((__local_mem__ M*)meanOutAddr + i * VL_B16), output_mean, pregLoop);
            DataCopy<M, StoreDist::DIST_PACK_B32>(
                ((__local_mem__ M*)rstdOutAddr + i * VL_B16), output_rstd, pregLoop);
        }
    }
}

// two_pass: CopyOutMeanRstd（内部调用 CastMeanRstd）
template <typename M>
__aicore__ inline void CopyOutMeanRstd(TQue<QuePosition::VECOUT, 1>& meanQueue,
    TQue<QuePosition::VECOUT, 1>& rstdQueue, const GlobalTensor<M>& meanGm, const GlobalTensor<M>& rstdGm,
    LocalTensor<float>& meanOutUb, LocalTensor<float>& rstdOutUb, int64_t offset, int64_t currentANum)
{
    if constexpr (!IsSameType<M, float>::value) {
        // float to bfloat16 or float16, input continue and output each repeat have only half value
        CastMeanRstd<M>(meanOutUb, rstdOutUb, currentANum);
        meanQueue.EnQue(meanOutUb);
        rstdQueue.EnQue(rstdOutUb);
        LocalTensor<M> meanInUb = meanQueue.template DeQue<M>();
        LocalTensor<M> rstdInUb = rstdQueue.template DeQue<M>();

        uint32_t castDmaCount = static_cast<uint32_t>(currentANum);
        uint32_t castDmaLoops = static_cast<uint32_t>(castDmaCount / VL_B32);
        if (castDmaLoops > 0) {
            DataCopyExtParams copyInParams;
            copyInParams.blockCount = castDmaLoops;
            copyInParams.blockLen = VL_B32 * sizeof(M);
            copyInParams.srcStride = (VECTOR_REG_WIDTH - VL_B32 * sizeof(M)) / BLOCK_SIZE;
            copyInParams.dstStride = 0;
            DataCopyPad(meanGm[offset], meanInUb, copyInParams);
            DataCopyPad(rstdGm[offset], rstdInUb, copyInParams);
        }
        // tail
        uint32_t tailSize = static_cast<uint32_t>(castDmaCount % VL_B32);
        if (tailSize > 0) {
            DataCopyExtParams copyInParamsTail;
            copyInParamsTail.blockCount = 1;
            copyInParamsTail.blockLen = tailSize * sizeof(M);
            copyInParamsTail.srcStride = 0;
            copyInParamsTail.dstStride = 0;
            DataCopyPad(meanGm[offset + castDmaLoops * VL_B32], meanInUb[castDmaLoops * VL_B16], copyInParamsTail);
            DataCopyPad(rstdGm[offset + castDmaLoops * VL_B32], rstdInUb[castDmaLoops * VL_B16], copyInParamsTail);
        }
        meanQueue.FreeTensor(meanInUb);
        rstdQueue.FreeTensor(rstdInUb);
    } else {
        meanQueue.EnQue(meanOutUb);
        rstdQueue.EnQue(rstdOutUb);
        LocalTensor<float> meanInUb = meanQueue.template DeQue<float>();
        LocalTensor<float> rstdInUb = rstdQueue.template DeQue<float>();
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = currentANum * sizeof(float);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad(meanGm[offset], meanInUb, copyInParams);
        DataCopyPad(rstdGm[offset], rstdInUb, copyInParams);
        meanQueue.FreeTensor(meanInUb);
        rstdQueue.FreeTensor(rstdInUb);
    }
}

// two_pass: CalculateMeanVarRLessThanVL
template <typename T>
__aicore__ inline void CalculateMeanVarRLessThanVL(__local_mem__ T* xInUb, __local_mem__ float* meanInUb,
    __local_mem__ float* rstdInUb, __local_mem__ float* xSubMeanUb, uint16_t currentANum, int64_t r,
    int64_t powerOfTwoForR, int64_t rAlign)
{
    uint32_t reduceNum = static_cast<uint32_t>(r);
    float n = static_cast<float>(1.0) / static_cast<float>(powerOfTwoForR);
    float nCorrectionFactor = static_cast<float>(powerOfTwoForR) / static_cast<float>(reduceNum);
    uint32_t aStride = static_cast<uint32_t>(rAlign);
    __VEC_SCOPE__
    {
        RegTensor<float> x;
        RegTensor<float> meanSum;
        RegTensor<float> mean;
        RegTensor<float> meanDup;
        RegTensor<float> xMeanSub;
        RegTensor<float> square;
        RegTensor<float> varSum;
        RegTensor<float> var;

        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
        uint32_t sreg0 = reduceNum;
        MaskReg pregLoop = UpdateMask<float>(sreg0);
        for (uint16_t a = 0; a < currentANum; a++) {
            LoadRegForDtype(xInUb, x, pregLoop, (a * aStride));
            Muls(meanSum, x, n, pregLoop);
            ReduceSum(mean, meanSum, pregLoop);
            Muls(mean, mean, nCorrectionFactor, pregOne);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanInUb + a, mean, pregOne);

            Duplicate(meanDup, mean, pregFull);
            Sub(xMeanSub, x, meanDup, pregLoop);
            StoreRegForDtype(xSubMeanUb, xMeanSub, pregLoop, (a * aStride));
            Mul(square, xMeanSub, xMeanSub, pregLoop);
            Muls(varSum, square, n, pregLoop);
            ReduceSum(var, varSum, pregLoop);
            Muls(var, var, nCorrectionFactor, pregOne);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdInUb + a, var, pregOne);
        }
    }
}

// two_pass: CalculateMeanVarRLessThanTwoVL
template <typename T>
__aicore__ inline void CalculateMeanVarRLessThanTwoVL(__local_mem__ T* xInUb, __local_mem__ float* meanInUb,
    __local_mem__ float* rstdInUb, __local_mem__ float* xSubMeanUb, uint16_t currentANum, int64_t r,
    int64_t powerOfTwoForR, int64_t rAlign)
{
    uint32_t reduceNum = static_cast<uint32_t>(r);
    float n = static_cast<float>(1.0) / static_cast<float>(powerOfTwoForR);
    float nCorrectionFactor = static_cast<float>(powerOfTwoForR) / static_cast<float>(reduceNum);
    uint32_t aStride = static_cast<uint32_t>(rAlign);
    uint32_t aTail = reduceNum - VL_B32;

    __VEC_SCOPE__
    {
        RegTensor<float> x1;
        RegTensor<float> x2;
        RegTensor<float> meanSum1;
        RegTensor<float> meanSum2;
        RegTensor<float> meanSum;
        RegTensor<float> mean;
        RegTensor<float> meanDup;
        RegTensor<float> xMeanSub1;
        RegTensor<float> xMeanSub2;
        RegTensor<float> square1;
        RegTensor<float> square2;
        RegTensor<float> varSum1;
        RegTensor<float> varSum2;
        RegTensor<float> varSum;
        RegTensor<float> var;

        MaskReg pregTail = UpdateMask<float>(aTail);
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();

        for (uint16_t a = 0; a < currentANum; a++) {
            LoadRegForDtype(xInUb, x1, pregFull, (a * aStride));
            LoadRegForDtype(xInUb + VL_B32, x2, pregTail, (a * aStride));
            Muls(meanSum1, x1, n, pregFull);
            Muls(meanSum2, x2, n, pregTail);
            Add(meanSum, meanSum1, meanSum2, pregFull);
            ReduceSum(mean, meanSum, pregFull);
            Muls(mean, mean, nCorrectionFactor, pregOne);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanInUb + a, mean, pregOne);

            Duplicate(meanDup, mean, pregFull);
            Sub(xMeanSub1, x1, meanDup, pregFull);
            Sub(xMeanSub2, x2, meanDup, pregTail);
            StoreRegForDtype(xSubMeanUb, xMeanSub1, pregFull, (a * aStride));
            StoreRegForDtype(xSubMeanUb, xMeanSub2, pregTail, (a * aStride + VL_B32));
            Mul(square1, xMeanSub1, xMeanSub1, pregFull);
            Mul(square2, xMeanSub2, xMeanSub2, pregTail);
            Muls(varSum1, square1, n, pregFull);
            Muls(varSum2, square2, n, pregTail);
            Add(varSum, varSum1, varSum2, pregFull);
            ReduceSum(var, varSum, pregFull);
            Muls(var, var, nCorrectionFactor, pregOne);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdInUb + a, var, pregOne);
        }
    }
}

// two_pass: CalculateMeanVarRCommon
template <typename T, int32_t LAST_LOOP_NUMS>
__aicore__ inline void CalculateMeanVarRCommon(__local_mem__ T* xInUb, __local_mem__ float* meanInUb,
    __local_mem__ float* rstdInUb, __local_mem__ float* xSubMeanUb, __local_mem__ float* tmpUb,
    uint16_t currentANum, int64_t rSize, int64_t powerOfTwoForR, int64_t rAlign)
{
    uint32_t reduceNum = static_cast<uint32_t>(rSize);
    float n = static_cast<float>(1.0) / static_cast<float>(powerOfTwoForR);
    float nCorrectionFactor = static_cast<float>(powerOfTwoForR) / static_cast<float>(reduceNum);
    uint32_t aStride = static_cast<uint32_t>(rAlign);

    uint32_t binaryAddQuotient =
        powerOfTwoForR >= rSize ? static_cast<uint32_t>(powerOfTwoForR) / NUM_TWO : static_cast<uint32_t>(powerOfTwoForR);
    uint16_t binaryAddQuotientLoop = (binaryAddQuotient + VL_B32 - 1) / VL_B32;

    uint32_t lastBinaryAddNum = binaryAddQuotient / VL_B32;
    uint32_t lastBinaryAddNumTmp = lastBinaryAddNum;
    uint32_t lastBinaryAddNumAlign = (binaryAddQuotient / VL_B32 + BLK_B32 - 1) / BLK_B32 * BLK_B32;

    uint32_t binaryAddRemainder = reduceNum - binaryAddQuotient;
    uint16_t binaryAddRemainderCeilLoop = (binaryAddRemainder + VL_B32 - 1) / VL_B32;
    uint16_t binaryAddRemainderFloorLoop = binaryAddRemainder / VL_B32;

    __VEC_SCOPE__
    {
        RegTensor<float> x1;
        RegTensor<float> x2;
        RegTensor<float> meanSum;
        RegTensor<float> mean;

        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
        MaskReg pregLoop;

        for (uint16_t a = 0; a < currentANum; a++) {
            uint32_t sregRemainder = binaryAddRemainder;
            for (uint16_t r = 0; r < binaryAddRemainderFloorLoop; r++) {
                pregLoop = UpdateMask<float>(sregRemainder);
                LoadRegForDtype(xInUb, x1, pregFull, (r * VL_B32 + a * aStride));
                LoadRegForDtype(xInUb + binaryAddQuotient, x2, pregFull, (r * VL_B32 + a * aStride));
                Muls(x1, x1, n, pregFull);
                Muls(x2, x2, n, pregFull);
                Add(meanSum, x1, x2, pregFull);
                ReduceSum(mean, meanSum, pregFull);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign + r), mean, pregOne);
            }
            for (uint16_t r = 0;
                 r < static_cast<uint16_t>(binaryAddRemainderCeilLoop - binaryAddRemainderFloorLoop); r++) {
                pregLoop = UpdateMask<float>(sregRemainder);
                LoadRegForDtype(
                    xInUb + binaryAddRemainderFloorLoop * VL_B32, x1, pregFull, (r * VL_B32 + a * aStride));
                LoadRegForDtype(
                    xInUb + binaryAddRemainderFloorLoop * VL_B32 + binaryAddQuotient, x2, pregLoop,
                    (r * VL_B32 + a * aStride));
                Muls(x1, x1, n, pregFull);
                Muls(x2, x2, n, pregLoop);
                Add(meanSum, x1, x2, pregFull);
                ReduceSum(mean, meanSum, pregFull);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign + binaryAddRemainderFloorLoop), mean,
                    pregOne);
            }
            for (uint16_t r = 0; r < static_cast<uint16_t>(binaryAddQuotientLoop - binaryAddRemainderCeilLoop);
                 r++) {
                LoadRegForDtype(
                    xInUb + binaryAddRemainderCeilLoop * VL_B32, x1, pregFull, (r * VL_B32 + a * aStride));
                Muls(x1, x1, n, pregFull);
                ReduceSum(mean, x1, pregFull);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign + binaryAddRemainderCeilLoop + r), mean,
                    pregOne);
            }
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        if constexpr (LAST_LOOP_NUMS == 1) {
            MaskReg pregLast = UpdateMask<float>(lastBinaryAddNum);
            for (uint16_t a = 0; a < currentANum; a++) {
                DataCopy(x1, tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign));
                ReduceSum(mean, x1, pregLast);
                Muls(mean, mean, nCorrectionFactor, pregOne);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanInUb + a, mean, pregOne);
            }
        } else if constexpr (LAST_LOOP_NUMS == 2) {
            uint32_t lastTailNum = lastBinaryAddNum - VL_B32;
            MaskReg pregLast = UpdateMask<float>(lastTailNum);
            RegTensor<float> shlReg;
            for (uint16_t a = 0; a < currentANum; a++) {
                DataCopy(x1, tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign));
                DataCopy(x2, tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign + VL_B32));
                ShiftLefts(
                    (RegTensor<uint32_t>&)shlReg, (RegTensor<uint32_t>&)x2, static_cast<int16_t>(0), pregLast);
                Add(x1, x1, shlReg, pregFull);
                ReduceSum(mean, x1, pregFull);
                Muls(mean, mean, nCorrectionFactor, pregOne);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanInUb + a, mean, pregOne);
            }
        }
    }
    __VEC_SCOPE__
    {
        RegTensor<float> x1;
        RegTensor<float> x2;
        RegTensor<float> mean;
        RegTensor<float> xMeanSub1;
        RegTensor<float> xMeanSub2;
        RegTensor<float> square1;
        RegTensor<float> square2;
        RegTensor<float> varSum;
        RegTensor<float> var;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
        MaskReg pregLoop;

        for (uint16_t a = 0; a < currentANum; a++) {
            DataCopy<float, LoadDist::DIST_BRC_B32>(mean, meanInUb + a);
            uint32_t sregRemainder = binaryAddRemainder;
            for (uint16_t r = 0; r < binaryAddRemainderFloorLoop; r++) {
                pregLoop = UpdateMask<float>(sregRemainder);
                LoadRegForDtype(xInUb, x1, pregFull, (r * VL_B32 + a * aStride));
                LoadRegForDtype(xInUb + binaryAddQuotient, x2, pregFull, (r * VL_B32 + a * aStride));
                Sub(xMeanSub1, x1, mean, pregFull);
                Sub(xMeanSub2, x2, mean, pregFull);
                StoreRegForDtype(xSubMeanUb, xMeanSub1, pregFull, (r * VL_B32 + a * aStride));
                StoreRegForDtype(
                    xSubMeanUb + binaryAddQuotient, xMeanSub2, pregFull, (r * VL_B32 + a * aStride));
                Mul(square1, xMeanSub1, xMeanSub1, pregFull);
                Mul(square2, xMeanSub2, xMeanSub2, pregFull);
                Muls(square1, square1, n, pregFull);
                Muls(square2, square2, n, pregFull);
                Add(varSum, square1, square2, pregFull);
                ReduceSum(var, varSum, pregFull);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign + r), var, pregOne);
            }
            for (uint16_t r = 0;
                 r < static_cast<uint16_t>(binaryAddRemainderCeilLoop - binaryAddRemainderFloorLoop); r++) {
                pregLoop = UpdateMask<float>(sregRemainder);
                LoadRegForDtype(
                    xInUb + binaryAddRemainderFloorLoop * VL_B32, x1, pregFull, (r * VL_B32 + a * aStride));
                LoadRegForDtype(
                    xInUb + binaryAddRemainderFloorLoop * VL_B32 + binaryAddQuotient, x2, pregLoop,
                    (r * VL_B32 + a * aStride));
                Sub(xMeanSub1, x1, mean, pregFull);
                Sub(xMeanSub2, x2, mean, pregLoop);
                StoreRegForDtype(
                    xSubMeanUb + binaryAddRemainderFloorLoop * VL_B32, xMeanSub1, pregFull,
                    (r * VL_B32 + a * aStride));
                StoreRegForDtype(
                    xSubMeanUb + binaryAddRemainderFloorLoop * VL_B32 + binaryAddQuotient, xMeanSub2, pregLoop,
                    (r * VL_B32 + a * aStride));
                Mul(square1, xMeanSub1, xMeanSub1, pregFull);
                Mul(square2, xMeanSub2, xMeanSub2, pregLoop);
                Muls(square1, square1, n, pregFull);
                Muls(square2, square2, n, pregLoop);
                Add(varSum, square1, square2, pregFull);
                ReduceSum(var, varSum, pregFull);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign + binaryAddRemainderFloorLoop), var,
                    pregOne);
            }
            for (uint16_t r = 0; r < static_cast<uint16_t>(binaryAddQuotientLoop - binaryAddRemainderCeilLoop);
                 r++) {
                LoadRegForDtype(
                    xInUb + binaryAddRemainderCeilLoop * VL_B32, x1, pregFull, (r * VL_B32 + a * aStride));
                Sub(xMeanSub1, x1, mean, pregFull);
                StoreRegForDtype(
                    xSubMeanUb + binaryAddRemainderCeilLoop * VL_B32, xMeanSub1, pregFull,
                    (r * VL_B32 + a * aStride));
                Mul(square1, xMeanSub1, xMeanSub1, pregFull);
                Muls(square1, square1, n, pregFull);
                ReduceSum(var, square1, pregFull);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign + binaryAddRemainderCeilLoop + r), var,
                    pregOne);
            }
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        if constexpr (LAST_LOOP_NUMS == 1) {
            MaskReg pregLast = UpdateMask<float>(lastBinaryAddNumTmp);
            for (uint16_t a = 0; a < currentANum; a++) {
                DataCopy(x1, tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign));
                ReduceSum(var, x1, pregLast);
                Muls(var, var, nCorrectionFactor, pregOne);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdInUb + a, var, pregOne);
            }
        } else if constexpr (LAST_LOOP_NUMS == 2) {
            uint32_t lastTailNum = lastBinaryAddNum - VL_B32;
            MaskReg pregLast = UpdateMask<float>(lastTailNum);
            RegTensor<float> shlReg;
            for (uint16_t a = 0; a < currentANum; a++) {
                DataCopy(x1, tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign));
                DataCopy(x2, tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign + VL_B32));
                ShiftLefts(
                    (RegTensor<uint32_t>&)shlReg, (RegTensor<uint32_t>&)x2, static_cast<int16_t>(0), pregLast);
                Add(x1, x1, shlReg, pregFull);
                ReduceSum(var, x1, pregFull);
                Muls(var, var, nCorrectionFactor, pregOne);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdInUb + a, var, pregOne);
            }
        }
    }
}

// two_pass / norm_not_equal_params: CalculateNormalizeVF（参数化 gamma/beta 类型、reduceNum、aStride）
template <typename T, typename U, bool hasGammaFlag, bool hasBetaFlag>
__aicore__ inline void CalculateNormalizeVF(__local_mem__ float* xSubMeanUb, __local_mem__ U* betaInUb,
    __local_mem__ U* gammaInUb, __local_mem__ T* yOutUb, __local_mem__ float* rstdOutUb, uint16_t currentANum,
    uint32_t reduceNum, uint32_t aStride)
{
    uint16_t loopCount = (reduceNum + VL_B32 - 1) / VL_B32;
    uint32_t remainderA = currentANum / NUM_TWO * NUM_TWO;
    uint16_t remainderLoop = currentANum - remainderA;
    __local_mem__ float* rstdOutUbPair = rstdOutUb + 1;
    __local_mem__ float* rstdOutUbRemainder = rstdOutUb + remainderA;

    __VEC_SCOPE__
    {
        RegTensor<float> beta;
        RegTensor<float> gamma;

        RegTensor<float> x1;
        RegTensor<float> y1;
        RegTensor<float> rsqrt1;
        RegTensor<float> x2;
        RegTensor<float> y2;
        RegTensor<float> rsqrt2;
        RegTensor<float> xRemainder;
        RegTensor<float> yRemainder;
        RegTensor<float> rsqrtRemainder;

        MaskReg pregLoop;

        for (uint16_t a = 0; a < static_cast<uint16_t>(currentANum / static_cast<uint16_t>(NUM_TWO)); a++) {
            DataCopy<float, LoadDist::DIST_BRC_B32>(rsqrt1, rstdOutUb + a * NUM_TWO);
            DataCopy<float, LoadDist::DIST_BRC_B32>(rsqrt2, rstdOutUbPair + a * NUM_TWO);
            uint32_t sreg0 = reduceNum;
            for (uint16_t r = 0; r < loopCount; r++) {
                pregLoop = UpdateMask<float>(sreg0);
                LoadRegForDtype(xSubMeanUb, x1, pregLoop, (r * VL_B32 + a * NUM_TWO * aStride));
                LoadRegForDtype(xSubMeanUb + aStride, x2, pregLoop, (r * VL_B32 + a * NUM_TWO * aStride));
                Mul(y1, x1, rsqrt1, pregLoop);
                Mul(y2, x2, rsqrt2, pregLoop);
                if constexpr (hasGammaFlag) {
                    LoadRegForDtype(gammaInUb, gamma, pregLoop, (r * VL_B32));
                }
                if constexpr (hasBetaFlag) {
                    LoadRegForDtype(betaInUb, beta, pregLoop, (r * VL_B32));
                }
                if constexpr (hasGammaFlag && hasBetaFlag) {
                    FusedMulDstAdd(y1, gamma, beta, pregLoop);
                    FusedMulDstAdd(y2, gamma, beta, pregLoop);
                } else {
                    if constexpr (hasGammaFlag) {
                        Mul(y1, y1, gamma, pregLoop);
                        Mul(y2, y2, gamma, pregLoop);
                    }
                    if constexpr (hasBetaFlag) {
                        Add(y1, y1, beta, pregLoop);
                        Add(y2, y2, beta, pregLoop);
                    }
                }
                StoreRegForDtype(yOutUb, y1, pregLoop, (r * VL_B32 + a * NUM_TWO * aStride));
                StoreRegForDtype(yOutUb + aStride, y2, pregLoop, (r * VL_B32 + a * NUM_TWO * aStride));
            }
        }
        for (uint16_t a = 0; a < remainderLoop; a++) {
            DataCopy<float, LoadDist::DIST_BRC_B32>(rsqrtRemainder, rstdOutUbRemainder);
            uint32_t sreg1 = reduceNum;
            for (uint16_t r = 0; r < loopCount; r++) {
                pregLoop = UpdateMask<float>(sreg1);
                LoadRegForDtype(xSubMeanUb + aStride * remainderA, xRemainder, pregLoop, (r * VL_B32));
                Mul(yRemainder, xRemainder, rsqrtRemainder, pregLoop);
                if constexpr (hasGammaFlag) {
                    LoadRegForDtype(gammaInUb, gamma, pregLoop, (r * VL_B32));
                }
                if constexpr (hasBetaFlag) {
                    LoadRegForDtype(betaInUb, beta, pregLoop, (r * VL_B32));
                }
                if constexpr (hasGammaFlag && hasBetaFlag) {
                    FusedMulDstAdd(yRemainder, gamma, beta, pregLoop);
                } else {
                    if constexpr (hasGammaFlag) {
                        Mul(yRemainder, yRemainder, gamma, pregLoop);
                    }
                    if constexpr (hasBetaFlag) {
                        Add(yRemainder, yRemainder, beta, pregLoop);
                    }
                }
                StoreRegForDtype(yOutUb + aStride * remainderA, yRemainder, pregLoop, (r * VL_B32));
            }
        }
    }
}

} // namespace LayerNormV3

#endif // LAYER_NORM_V3_COMMON_H
