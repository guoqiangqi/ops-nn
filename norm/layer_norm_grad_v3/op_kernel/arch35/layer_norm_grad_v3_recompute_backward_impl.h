/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file layer_norm_grad_v3_recompute_backward_impl.h
 * \brief
 */

#ifndef LAYER_NORM_GRAD_V3_RECOMPUTE_BACKWARD_IMPL_
#define LAYER_NORM_GRAD_V3_RECOMPUTE_BACKWARD_IMPL_

#include "layer_norm_grad_v3_recompute.h"
#include "layer_norm_grad_v3_base.h"

namespace LayerNormGradV3 {
using namespace AscendC;

template <typename T, typename U>
__aicore__ inline void LayerNormGradV3RecomputeBackward<T, U>::Init(
    GM_ADDR dy, GM_ADDR x, GM_ADDR rstd, GM_ADDR mean, GM_ADDR gamma, GM_ADDR pdX, GM_ADDR workspace,
    const LayerNormGradV3TilingDataRecompute* tilingData, TPipe* pipeIn)
{
    td_ = tilingData;
    // Init
    if (GetBlockIdx() >= td_->backwardBlockDim) {
        return;
    }
    MainBlockCount = FloorDiv(static_cast<int64_t>(td_->row), static_cast<int64_t>(td_->backwardMainBlockFactor));
    TailBlockCount = td_->backwardBlockDim - MainBlockCount;
    TailBlockFactor = td_->row - MainBlockCount * td_->backwardMainBlockFactor;

    if (GetBlockIdx() < MainBlockCount) {
        Mloop =
            FloorDiv(static_cast<int64_t>(td_->backwardMainBlockFactor), static_cast<int64_t>(td_->backwardMfactor));
        Mtail = td_->backwardMainBlockFactor - Mloop * td_->backwardMfactor;
        CurrentBlockFactor = td_->backwardMainBlockFactor;
    } else {
        Mloop = FloorDiv(static_cast<int64_t>(TailBlockFactor), static_cast<int64_t>(td_->backwardMfactor));
        Mtail = TailBlockFactor - Mloop * td_->backwardMfactor;
        CurrentBlockFactor = TailBlockFactor;
    }
    Nloop = FloorDiv(static_cast<int64_t>(td_->col), static_cast<int64_t>(td_->backwardNfactor));
    NTotalLoop = CeilDiv(static_cast<int64_t>(td_->col), static_cast<int64_t>(td_->backwardNfactor));
    Ntail = td_->col - Nloop * td_->backwardNfactor;
    BasicBlockLoop = FindNearestPower2(NTotalLoop);
    MainFoldCount = Nloop - BasicBlockLoop;

    NfactorBlockAligned =
        Aligned(static_cast<int64_t>(td_->backwardNfactor * sizeof(float)), static_cast<int64_t>(GetUbBlockSize())) /
        sizeof(float);
    MfactorBlockAligned =
        Aligned(static_cast<int64_t>(td_->backwardMfactor * sizeof(float)), static_cast<int64_t>(GetUbBlockSize())) /
        sizeof(float);

    if (BasicBlockLoop == 0) {
        CacheBufferCount = 1;
        ResultCacheID = 0;
    } else {
        CacheBufferCount = 64 - clz(BasicBlockLoop);
        ResultCacheID = GetCacheID(BasicBlockLoop - 1);
    }

    // Init GM Tensor
    dyInTensorGM.SetGlobalBuffer(
        (__gm__ T*)dy + GetBlockIdx() * td_->backwardMainBlockFactor * td_->col, CurrentBlockFactor * td_->col);
    xInTensorGM.SetGlobalBuffer(
        (__gm__ T*)x + GetBlockIdx() * td_->backwardMainBlockFactor * td_->col, CurrentBlockFactor * td_->col);
    rstdInTensorGM.SetGlobalBuffer(
        (__gm__ float*)rstd + GetBlockIdx() * td_->backwardMainBlockFactor, CurrentBlockFactor);
    meanInTensorGM.SetGlobalBuffer(
        (__gm__ float*)mean + GetBlockIdx() * td_->backwardMainBlockFactor, CurrentBlockFactor);
    gammaInTensorGM.SetGlobalBuffer((__gm__ U*)gamma, td_->col);
    pdXOutTensorGM.SetGlobalBuffer(
        (__gm__ T*)pdX + GetBlockIdx() * td_->backwardMainBlockFactor * td_->col, CurrentBlockFactor * td_->col);

    // Init Pipe
    pipe_ = pipeIn;
    pipe_->InitBuffer(inQueueDy, 3, td_->backwardMfactor * NfactorBlockAligned * sizeof(float));
    pipe_->InitBuffer(inQueueX, 3, td_->backwardMfactor * NfactorBlockAligned * sizeof(float));
    pipe_->InitBuffer(inQueueParam, 4, MfactorBlockAligned * sizeof(float));
    pipe_->InitBuffer(inQueueGamma, 2, NfactorBlockAligned * sizeof(float));
    pipe_->InitBuffer(outQueueDx, 1, td_->backwardMfactor * NfactorBlockAligned * sizeof(float));
    pipe_->InitBuffer(tempBuffer, MfactorBlockAligned * sizeof(float));
    pipe_->InitBuffer(cacheBuffer0, CacheBufferCount * MfactorBlockAligned * sizeof(float));
    pipe_->InitBuffer(cacheBuffer1, CacheBufferCount * MfactorBlockAligned * sizeof(float));

    int64_t ceilVLCount =
        CeilDiv(static_cast<int64_t>(NfactorBlockAligned * sizeof(float)), static_cast<int64_t>(GetVRegSize()));
    int64_t foldPoint = FindNearestPower2(ceilVLCount);
    int64_t foldSize = Aligned(static_cast<int64_t>(foldPoint), static_cast<int64_t>(GetUbBlockSize() / sizeof(float)));
    pipe_->InitBuffer(reduceSumTempBuffer, MfactorBlockAligned * foldSize * sizeof(float));
}

template <typename T, typename U>
__aicore__ inline void LayerNormGradV3RecomputeBackward<T, U>::Process()
{
    // Process
    if (!td_->pdxIsRequire) {
        return;
    }

    if (GetBlockIdx() >= td_->backwardBlockDim) {
        return;
    }
    tempTensor = tempBuffer.Get<float>();
    cacheTensor0 = cacheBuffer0.Get<float>();
    cacheTensor1 = cacheBuffer1.Get<float>();
    reduceSumTempTensor = reduceSumTempBuffer.Get<float>();
    sum1Tensor = cacheTensor0[ResultCacheID * MfactorBlockAligned];
    sum2Tensor = cacheTensor1[ResultCacheID * MfactorBlockAligned];

    // Process Main
    PipeBarrier<PIPE_ALL>();
    for (int64_t mi = 0; mi < Mloop; ++mi) {
        Prologue(mi, td_->backwardMfactor);
        for (int64_t basicBlockIdx = 0; basicBlockIdx < BasicBlockLoop; ++basicBlockIdx) {
            ProcessMainBlock(mi, basicBlockIdx, td_->backwardMfactor, td_->backwardNfactor);
            if (basicBlockIdx < MainFoldCount) {
                ProcessFoldBlock(mi, basicBlockIdx, td_->backwardMfactor, td_->backwardNfactor);
            } else if (basicBlockIdx == MainFoldCount && Ntail > 0) {
                ProcessFoldBlock(mi, basicBlockIdx, td_->backwardMfactor, Ntail);
            }
            ProcessSummation(mi, basicBlockIdx, td_->backwardMfactor, td_->backwardNfactor);
        }

        if (BasicBlockLoop == 0) {
            if (td_->col == td_->backwardNfactor) {
                ProcessMainBlock(mi, 0, td_->backwardMfactor, td_->backwardNfactor);
                ProcessSummation(mi, 0, td_->backwardMfactor, td_->backwardNfactor);
            } else {
                ProcessMainBlock(mi, 0, td_->backwardMfactor, Ntail);
                ProcessSummation(mi, 0, td_->backwardMfactor, Ntail);
            }
        }

        for (int64_t ni = 0; ni < Nloop; ++ni) {
            ProcessX(mi, ni, td_->backwardMfactor, td_->backwardNfactor);
        }
        if (Ntail > 0) {
            ProcessX(mi, Nloop, td_->backwardMfactor, Ntail);
        }
        Epilogue();
    }

    // Process Tail
    if (Mtail > 0) {
        Prologue(Mloop, Mtail);
        for (int64_t basicBlockIdx = 0; basicBlockIdx < BasicBlockLoop; ++basicBlockIdx) {
            ProcessMainBlock(Mloop, basicBlockIdx, Mtail, td_->backwardNfactor);
            if (basicBlockIdx < MainFoldCount) {
                ProcessFoldBlock(Mloop, basicBlockIdx, Mtail, td_->backwardNfactor);
            } else if (basicBlockIdx == MainFoldCount && Ntail > 0) {
                ProcessFoldBlock(Mloop, basicBlockIdx, Mtail, Ntail);
            }
            ProcessSummation(Mloop, basicBlockIdx, Mtail, td_->backwardNfactor);
        }

        if (BasicBlockLoop == 0) {
            if (td_->col == td_->backwardNfactor) {
                ProcessMainBlock(Mloop, 0, Mtail, td_->backwardNfactor);
                ProcessSummation(Mloop, 0, Mtail, td_->backwardNfactor);
            } else {
                ProcessMainBlock(Mloop, 0, Mtail, Ntail);
                ProcessSummation(Mloop, 0, Mtail, Ntail);
            }
        }

        for (int64_t ni = 0; ni < Nloop; ++ni) {
            ProcessX(Mloop, ni, Mtail, td_->backwardNfactor);
        }
        if (Ntail > 0) {
            ProcessX(Mloop, Nloop, Mtail, Ntail);
        }
        Epilogue();
    }
}

template <typename T, typename U>
__aicore__ inline void LayerNormGradV3RecomputeBackward<T, U>::Prologue(const int64_t mi, const int64_t mfactor)
{
    // Prologue
    int64_t offset = mi * td_->backwardMfactor;
    mean_ = inQueueParam.template AllocTensor<float>();
    CopyIn(mean_, meanInTensorGM[offset], mfactor);
    inQueueParam.EnQue(mean_);
    mean_ = inQueueParam.template DeQue<float>();

    rstd_ = inQueueParam.template AllocTensor<float>();
    CopyIn(rstd_, rstdInTensorGM[offset], mfactor);
    inQueueParam.EnQue(rstd_);
    rstd_ = inQueueParam.template DeQue<float>();
}

template <typename T, typename U>
__aicore__ inline void LayerNormGradV3RecomputeBackward<T, U>::ProcessMainBlock(
    const int64_t mi, const int64_t basicBlockIdx, const int64_t mfactor, const int64_t nfactor)
{
    // Process Main Block
    int64_t offset = mi * td_->backwardMfactor * td_->col + basicBlockIdx * td_->backwardNfactor;
    sum1Main_ = inQueueDy.template AllocTensor<float>();
    if constexpr (IsSameType<T, float>::value) {
        CopyIn(sum1Main_.ReinterpretCast<T>(), dyInTensorGM[offset], mfactor, nfactor, NfactorBlockAligned, td_->col);
        inQueueDy.EnQue(sum1Main_);
        sum1Main_ = inQueueDy.template DeQue<float>();
    } else if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
        LocalTensor<T> castTempTensor = sum1Main_.ReinterpretCast<T>()[NfactorBlockAligned];
        CopyIn(castTempTensor, dyInTensorGM[offset], mfactor, nfactor, 2 * NfactorBlockAligned, td_->col);
        inQueueDy.EnQue(sum1Main_);
        sum1Main_ = inQueueDy.template DeQue<float>();
        CastToFp32From<T>(sum1Main_, castTempTensor, mfactor, nfactor, NfactorBlockAligned);
    }

    offset = basicBlockIdx * td_->backwardNfactor;
    LocalTensor<float> gammaMain_ = inQueueGamma.template AllocTensor<float>();
    if constexpr (IsSameType<U, float>::value) {
        CopyIn(gammaMain_.ReinterpretCast<U>(), gammaInTensorGM[offset], nfactor);
        inQueueGamma.EnQue(gammaMain_);
        gammaMain_ = inQueueGamma.template DeQue<float>();
    } else if constexpr (IsSameType<U, bfloat16_t>::value || IsSameType<U, half>::value) {
        LocalTensor<U> castTempTensor = gammaMain_.ReinterpretCast<U>()[NfactorBlockAligned];
        CopyIn(castTempTensor, gammaInTensorGM[offset], nfactor);
        inQueueGamma.EnQue(gammaMain_);
        gammaMain_ = inQueueGamma.template DeQue<float>();
        CastToFp32From<U>(gammaMain_, castTempTensor, nfactor);
    }
    NlastBroadcastMul(sum1Main_, sum1Main_, gammaMain_, mfactor, NfactorBlockAligned);
    inQueueGamma.FreeTensor(gammaMain_);

    offset = mi * td_->backwardMfactor * td_->col + basicBlockIdx * td_->backwardNfactor;
    sum2Main_ = inQueueX.template AllocTensor<float>();
    if constexpr (IsSameType<T, float>::value) {
        CopyIn(sum2Main_.ReinterpretCast<T>(), xInTensorGM[offset], mfactor, nfactor, NfactorBlockAligned, td_->col);
        inQueueX.EnQue(sum2Main_);
        sum2Main_ = inQueueX.template DeQue<float>();
    } else if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
        LocalTensor<T> castTempTensor = sum2Main_.ReinterpretCast<T>()[NfactorBlockAligned];
        CopyIn(castTempTensor, xInTensorGM[offset], mfactor, nfactor, 2 * NfactorBlockAligned, td_->col);
        inQueueX.EnQue(sum2Main_);
        sum2Main_ = inQueueX.template DeQue<float>();
        CastToFp32From<T>(sum2Main_, castTempTensor, mfactor, nfactor, NfactorBlockAligned);
    }
    Normalize(sum2Main_, sum2Main_, mean_, rstd_, mfactor, NfactorBlockAligned);
    VectorMul(sum2Main_, sum2Main_, sum1Main_, mfactor * NfactorBlockAligned);
}

template <typename T, typename U>
__aicore__ inline void LayerNormGradV3RecomputeBackward<T, U>::ProcessFoldBlock(
    const int64_t mi, const int64_t basicBlockIdx, const int64_t mfactor, const int64_t nfactor)
{
    // Process Fold Block
    int64_t offset = mi * td_->backwardMfactor * td_->col + (basicBlockIdx + BasicBlockLoop) * td_->backwardNfactor;
    LocalTensor<float> dyFold_ = inQueueDy.template AllocTensor<float>();
    if constexpr (IsSameType<T, float>::value) {
        CopyIn(dyFold_.ReinterpretCast<T>(), dyInTensorGM[offset], mfactor, nfactor, NfactorBlockAligned, td_->col);
        inQueueDy.EnQue(dyFold_);
        dyFold_ = inQueueDy.template DeQue<float>();
    } else if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
        LocalTensor<T> castTempTensor = dyFold_.ReinterpretCast<T>()[NfactorBlockAligned];
        CopyIn(castTempTensor, dyInTensorGM[offset], mfactor, nfactor, 2 * NfactorBlockAligned, td_->col);
        inQueueDy.EnQue(dyFold_);
        dyFold_ = inQueueDy.template DeQue<float>();
        CastToFp32From<T>(dyFold_, castTempTensor, mfactor, nfactor, NfactorBlockAligned);
    }

    offset = (basicBlockIdx + BasicBlockLoop) * td_->backwardNfactor;
    LocalTensor<float> gammaFold_ = inQueueGamma.template AllocTensor<float>();
    if constexpr (IsSameType<U, float>::value) {
        CopyIn(gammaFold_.ReinterpretCast<U>(), gammaInTensorGM[offset], nfactor);
        inQueueGamma.EnQue(gammaFold_);
        gammaFold_ = inQueueGamma.template DeQue<float>();
    } else if constexpr (IsSameType<U, bfloat16_t>::value || IsSameType<U, half>::value) {
        LocalTensor<U> castTempTensor = gammaFold_.ReinterpretCast<U>()[NfactorBlockAligned];
        CopyIn(castTempTensor, gammaInTensorGM[offset], nfactor);
        inQueueGamma.EnQue(gammaFold_);
        gammaFold_ = inQueueGamma.template DeQue<float>();
        CastToFp32From<U>(gammaFold_, castTempTensor, nfactor);
    }

    NlastBroadcastMul(dyFold_, dyFold_, gammaFold_, mfactor, NfactorBlockAligned);
    inQueueGamma.FreeTensor(gammaFold_);

    offset = mi * td_->backwardMfactor * td_->col + (basicBlockIdx + BasicBlockLoop) * td_->backwardNfactor;
    LocalTensor<float> xFold_ = inQueueX.template AllocTensor<float>();
    if constexpr (IsSameType<T, float>::value) {
        CopyIn(xFold_.ReinterpretCast<T>(), xInTensorGM[offset], mfactor, nfactor, NfactorBlockAligned, td_->col);
        inQueueX.EnQue(xFold_);
        xFold_ = inQueueX.template DeQue<float>();
    } else if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
        LocalTensor<T> castTempTensor = xFold_.ReinterpretCast<T>()[NfactorBlockAligned];
        CopyIn(castTempTensor, xInTensorGM[offset], mfactor, nfactor, 2 * NfactorBlockAligned, td_->col);
        inQueueX.EnQue(xFold_);
        xFold_ = inQueueX.template DeQue<float>();
        CastToFp32From<T>(xFold_, castTempTensor, mfactor, nfactor, NfactorBlockAligned);
    }
    Normalize(xFold_, xFold_, mean_, rstd_, mfactor, NfactorBlockAligned);
    VectorMul(xFold_, xFold_, dyFold_, mfactor * NfactorBlockAligned);

    VectorAdd(sum1Main_, sum1Main_, dyFold_, mfactor, nfactor, NfactorBlockAligned);
    inQueueDy.FreeTensor(dyFold_);
    VectorAdd(sum2Main_, sum2Main_, xFold_, mfactor, nfactor, NfactorBlockAligned);
    inQueueX.FreeTensor(xFold_);
}

template <typename T, typename U>
__aicore__ inline void LayerNormGradV3RecomputeBackward<T, U>::ProcessSummation(
    const int64_t mi, const int64_t basicBlockIdx, const int64_t mfactor, const int64_t nfactor)
{
    // Process Summation
    int64_t cacheID = GetCacheID(basicBlockIdx);
    LastReduceSum(tempTensor, sum1Main_, reduceSumTempTensor, mfactor, nfactor, NfactorBlockAligned);
    inQueueDy.FreeTensor(sum1Main_);
    UpdateCache(cacheTensor0, tempTensor, cacheID, MfactorBlockAligned, mfactor);
    LastReduceSum(tempTensor, sum2Main_, reduceSumTempTensor, mfactor, nfactor, NfactorBlockAligned);
    inQueueX.FreeTensor(sum2Main_);
    UpdateCache(cacheTensor1, tempTensor, cacheID, MfactorBlockAligned, mfactor);
}

template <typename T, typename U>
__aicore__ inline void LayerNormGradV3RecomputeBackward<T, U>::ProcessX(
    const int64_t mi, const int64_t ni, const int64_t mfactor, const int64_t nfactor)
{
    // Process X
    int64_t offset = mi * td_->backwardMfactor * td_->col + ni * td_->backwardNfactor;
    LocalTensor<float> x_ = inQueueX.template AllocTensor<float>();
    if constexpr (IsSameType<T, float>::value) {
        CopyIn(x_.ReinterpretCast<T>(), xInTensorGM[offset], mfactor, nfactor, NfactorBlockAligned, td_->col);
        inQueueX.EnQue(x_);
        x_ = inQueueX.template DeQue<float>();
    } else if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
        LocalTensor<T> castTempTensor = x_.ReinterpretCast<T>()[NfactorBlockAligned];
        CopyIn(castTempTensor, xInTensorGM[offset], mfactor, nfactor, 2 * NfactorBlockAligned, td_->col);
        inQueueX.EnQue(x_);
        x_ = inQueueX.template DeQue<float>();
        CastToFp32From<T>(x_, castTempTensor, mfactor, nfactor, NfactorBlockAligned);
    }
    Normalize(x_, x_, mean_, rstd_, mfactor, NfactorBlockAligned);

    LocalTensor<float> dy_ = inQueueDy.template AllocTensor<float>();
    if constexpr (IsSameType<T, float>::value) {
        CopyIn(dy_.ReinterpretCast<T>(), dyInTensorGM[offset], mfactor, nfactor, NfactorBlockAligned, td_->col);
        inQueueDy.EnQue(dy_);
        dy_ = inQueueDy.template DeQue<float>();
    } else if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
        LocalTensor<T> castTempTensor = dy_.ReinterpretCast<T>()[NfactorBlockAligned];
        CopyIn(castTempTensor, dyInTensorGM[offset], mfactor, nfactor, 2 * NfactorBlockAligned, td_->col);
        inQueueDy.EnQue(dy_);
        dy_ = inQueueDy.template DeQue<float>();
        CastToFp32From<T>(dy_, castTempTensor, mfactor, nfactor, NfactorBlockAligned);
    }

    LocalTensor<float> gamma_ = inQueueGamma.template AllocTensor<float>();
    if constexpr (IsSameType<U, float>::value) {
        CopyIn(gamma_.ReinterpretCast<U>(), gammaInTensorGM[ni * td_->backwardNfactor], nfactor);
        inQueueGamma.EnQue(gamma_);
        gamma_ = inQueueGamma.template DeQue<float>();
    } else if constexpr (IsSameType<U, bfloat16_t>::value || IsSameType<U, half>::value) {
        LocalTensor<U> castTempTensor = gamma_.ReinterpretCast<U>()[NfactorBlockAligned];
        CopyIn(castTempTensor, gammaInTensorGM[ni * td_->backwardNfactor], nfactor);
        inQueueGamma.EnQue(gamma_);
        gamma_ = inQueueGamma.template DeQue<float>();
        CastToFp32From<U>(gamma_, castTempTensor, nfactor);
    }

    LocalTensor<float> dx_ = outQueueDx.template AllocTensor<float>();
    ComputeDx(dx_, dy_, x_, gamma_, sum1Tensor, sum2Tensor, rstd_, mfactor, nfactor, NfactorBlockAligned);
    inQueueDy.FreeTensor(dy_);
    inQueueX.FreeTensor(x_);
    inQueueGamma.FreeTensor(gamma_);

    if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
        LocalTensor<T> castTempTensor = dx_.ReinterpretCast<T>();
        CastFromFp32To<T>(castTempTensor, dx_, mfactor, nfactor, NfactorBlockAligned);
    }
    outQueueDx.EnQue(dx_);
    dx_ = outQueueDx.template DeQue<float>();
    if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
        CopyOut(pdXOutTensorGM[offset], dx_.ReinterpretCast<T>(), mfactor, nfactor, td_->col, 2 * NfactorBlockAligned);
    } else if constexpr (IsSameType<T, float>::value) {
        CopyOut(pdXOutTensorGM[offset], dx_.ReinterpretCast<T>(), mfactor, nfactor, td_->col, NfactorBlockAligned);
    }
    outQueueDx.FreeTensor(dx_);
}

template <typename T, typename U>
__aicore__ inline void LayerNormGradV3RecomputeBackward<T, U>::ComputeDx(
    const LocalTensor<float>& dstTensor, const LocalTensor<float>& dyTensor, const LocalTensor<float>& xTensor,
    const LocalTensor<float>& gammaTensor, const LocalTensor<float>& sum1Tensor, const LocalTensor<float>& sum2Tensor,
    const LocalTensor<float>& rstdTensor, const int64_t rowSize, const int64_t colSize, const int64_t stride)
{
    // Compute Dx
    constexpr static uint32_t VL = GetVRegSize() / sizeof(float);
    uint16_t outerLoopTimes = rowSize;
    uint16_t innerLoopTimes =
        CeilDiv(static_cast<int64_t>(colSize * sizeof(float)), static_cast<int64_t>(GetVRegSize()));
    uint32_t outerLoopStride = stride;
    uint32_t innerLoopStride = VL;
    float floatN = static_cast<float>(td_->col);
    float reciprocalN = static_cast<float>(1) / floatN;

    if (innerLoopTimes == 1) {
        __VEC_SCOPE__
        {
            __local_mem__ float* dst = (__local_mem__ float*)dstTensor.GetPhyAddr();
            __local_mem__ float* dy = (__local_mem__ float*)dyTensor.GetPhyAddr();
            __local_mem__ float* x = (__local_mem__ float*)xTensor.GetPhyAddr();
            __local_mem__ float* gamma = (__local_mem__ float*)gammaTensor.GetPhyAddr();
            __local_mem__ float* sum1 = (__local_mem__ float*)sum1Tensor.GetPhyAddr();
            __local_mem__ float* sum2 = (__local_mem__ float*)sum2Tensor.GetPhyAddr();
            __local_mem__ float* rstd = (__local_mem__ float*)rstdTensor.GetPhyAddr();
            uint32_t count;

            AscendC::MicroAPI::RegTensor<float> xReg, dyReg, dxReg;
            AscendC::MicroAPI::RegTensor<float> sum1Reg, sum2Reg, rstdReg;
            AscendC::MicroAPI::RegTensor<float> gammaReg;
            AscendC::MicroAPI::RegTensor<float> Reg0, Reg1, Reg2, Reg3, Reg4, Reg5;
            AscendC::MicroAPI::MaskReg pMask;
            count = static_cast<uint32_t>(colSize);
            pMask = AscendC::MicroAPI::UpdateMask<float>(count);
            for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(sum1Reg, (__local_mem__ float*)sum1 + i);
                DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(sum2Reg, (__local_mem__ float*)sum2 + i);
                DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(rstdReg, (__local_mem__ float*)rstd + i);
                DataCopy(dyReg, (__local_mem__ float*)dy + i * outerLoopStride + 0 * innerLoopStride);
                DataCopy(xReg, (__local_mem__ float*)x + i * outerLoopStride + 0 * innerLoopStride);
                DataCopy(gammaReg, (__local_mem__ float*)gamma + 0 * innerLoopStride);
                Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(Reg0, dyReg, gammaReg, pMask);
                Muls<float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(Reg1, Reg0, floatN, pMask);
                Sub<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(Reg2, Reg1, sum1Reg, pMask);
                Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(Reg3, xReg, sum2Reg, pMask);
                Sub<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(Reg4, Reg2, Reg3, pMask);
                Muls<float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(Reg5, Reg4, reciprocalN, pMask);
                Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(dxReg, Reg5, rstdReg, pMask);
                DataCopy((__local_mem__ float*)dst + i * outerLoopStride + 0 * innerLoopStride, dxReg, pMask);
            }
        }
    } else {
        __VEC_SCOPE__
        {
            __local_mem__ float* dst = (__local_mem__ float*)dstTensor.GetPhyAddr();
            __local_mem__ float* dy = (__local_mem__ float*)dyTensor.GetPhyAddr();
            __local_mem__ float* x = (__local_mem__ float*)xTensor.GetPhyAddr();
            __local_mem__ float* gamma = (__local_mem__ float*)gammaTensor.GetPhyAddr();
            __local_mem__ float* sum1 = (__local_mem__ float*)sum1Tensor.GetPhyAddr();
            __local_mem__ float* sum2 = (__local_mem__ float*)sum2Tensor.GetPhyAddr();
            __local_mem__ float* rstd = (__local_mem__ float*)rstdTensor.GetPhyAddr();
            uint32_t count;

            AscendC::MicroAPI::RegTensor<float> xReg, dyReg, dxReg;
            AscendC::MicroAPI::RegTensor<float> sum1Reg, sum2Reg, rstdReg;
            AscendC::MicroAPI::RegTensor<float> gammaReg;
            AscendC::MicroAPI::RegTensor<float> Reg0, Reg1, Reg2, Reg3, Reg4, Reg5;
            AscendC::MicroAPI::MaskReg pMask;
            for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                count = static_cast<uint32_t>(colSize);
                DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(sum1Reg, (__local_mem__ float*)sum1 + i);
                DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(sum2Reg, (__local_mem__ float*)sum2 + i);
                DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(rstdReg, (__local_mem__ float*)rstd + i);
                for (uint16_t j = 0; j < innerLoopTimes; ++j) {
                    pMask = AscendC::MicroAPI::UpdateMask<float>(count);
                    DataCopy(dyReg, (__local_mem__ float*)dy + i * outerLoopStride + j * innerLoopStride);
                    DataCopy(xReg, (__local_mem__ float*)x + i * outerLoopStride + j * innerLoopStride);
                    DataCopy(gammaReg, (__local_mem__ float*)gamma + j * innerLoopStride);
                    Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(Reg0, dyReg, gammaReg, pMask);
                    Muls<float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(Reg1, Reg0, floatN, pMask);
                    Sub<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(Reg2, Reg1, sum1Reg, pMask);
                    Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(Reg3, xReg, sum2Reg, pMask);
                    Sub<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(Reg4, Reg2, Reg3, pMask);
                    Muls<float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(Reg5, Reg4, reciprocalN, pMask);
                    Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(dxReg, Reg5, rstdReg, pMask);
                    DataCopy((__local_mem__ float*)dst + i * outerLoopStride + j * innerLoopStride, dxReg, pMask);
                }
            }
        }
    }
}

template <typename T, typename U>
__aicore__ inline void LayerNormGradV3RecomputeBackward<T, U>::Epilogue()
{
    // Epilogue
    inQueueParam.FreeTensor(mean_);
    inQueueParam.FreeTensor(rstd_);
}
} // namespace LayerNormGradV3
#endif
