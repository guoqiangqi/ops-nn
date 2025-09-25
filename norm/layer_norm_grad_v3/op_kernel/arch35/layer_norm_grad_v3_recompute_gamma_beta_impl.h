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
 * \file layer_norm_grad_v3_recompute_gamma_beta_impl.h
 * \brief
 */

#ifndef LAYER_NORM_GRAD_V3_RECOMPUTE_GAMMA_BETA_IMPL_
#define LAYER_NORM_GRAD_V3_RECOMPUTE_GAMMA_BETA_IMPL_

#include "layer_norm_grad_v3_recompute.h"
#include "layer_norm_grad_v3_base.h"

namespace LayerNormGradV3 {
using namespace AscendC;
template <typename T>
__aicore__ inline void LayerNormGradV3RecomputeGammaBeta<T>::Init(
    GM_ADDR dy, GM_ADDR x, GM_ADDR rstd, GM_ADDR mean, GM_ADDR pdGamma, GM_ADDR pdBeta, GM_ADDR workspace,
    const LayerNormGradV3TilingDataRecompute* tilingData, TPipe* pipeIn)
{
    // Init
    td_ = tilingData;
    if (GetBlockIdx() >= td_->gammaBetaBlockDim) {
        return;
    }
    MainBlockCount = FloorDiv(static_cast<int64_t>(td_->col), static_cast<int64_t>(td_->gammaBetaMainBlockFactor));
    TailBlockCount = td_->gammaBetaBlockDim - MainBlockCount;
    TailBlockFactor = td_->col - MainBlockCount * td_->gammaBetaMainBlockFactor;
    if (GetBlockIdx() < MainBlockCount) {
        Nloop =
            FloorDiv(static_cast<int64_t>(td_->gammaBetaMainBlockFactor), static_cast<int64_t>(td_->gammaBetaNfactor));
        Ntail = td_->gammaBetaMainBlockFactor - Nloop * td_->gammaBetaNfactor;
    } else {
        Nloop = FloorDiv(static_cast<int64_t>(TailBlockFactor), static_cast<int64_t>(td_->gammaBetaNfactor));
        Ntail = TailBlockFactor - Nloop * td_->gammaBetaNfactor;
    }
    Mloop = FloorDiv(static_cast<int64_t>(td_->row), static_cast<int64_t>(td_->gammaBetaMfactor));
    MTotalLoop = CeilDiv(static_cast<int64_t>(td_->row), static_cast<int64_t>(td_->gammaBetaMfactor));
    Mtail = td_->row - Mloop * td_->gammaBetaMfactor;
    BasicBlockLoop = FindNearestPower2(MTotalLoop);
    MainFoldCount = Mloop - BasicBlockLoop;

    if (BasicBlockLoop == 0) {
        CacheBufferCount = 1;
        ResultCacheID = 0;
    } else {
        CacheBufferCount = 64 - clz(BasicBlockLoop);
        ResultCacheID = GetCacheID(BasicBlockLoop - 1);
    }

    NfactorBlockAligned = td_->gammaBetaNfactorBlockAligned;
    MfactorBlockAligned = td_->gammaBetaMfactorBlockAligned;

    // Init GM Tensor
    dyInTensorGM.SetGlobalBuffer(
        (__gm__ T*)dy + GetBlockIdx() * td_->gammaBetaMainBlockFactor,
        td_->row * td_->col - GetBlockIdx() * td_->gammaBetaMainBlockFactor);
    xInTensorGM.SetGlobalBuffer(
        (__gm__ T*)x + GetBlockIdx() * td_->gammaBetaMainBlockFactor,
        td_->row * td_->col - GetBlockIdx() * td_->gammaBetaMainBlockFactor);
    rstdInTensorGM.SetGlobalBuffer((__gm__ float*)rstd, td_->row);
    meanInTensorGM.SetGlobalBuffer((__gm__ float*)mean, td_->row);
    pdGammaOutTensorGM.SetGlobalBuffer(
        (__gm__ float*)pdGamma + GetBlockIdx() * td_->gammaBetaMainBlockFactor,
        td_->col - GetBlockIdx() * td_->gammaBetaMainBlockFactor);
    pdBetaOutTensorGM.SetGlobalBuffer(
        (__gm__ float*)pdBeta + GetBlockIdx() * td_->gammaBetaMainBlockFactor,
        td_->col - GetBlockIdx() * td_->gammaBetaMainBlockFactor);

    // Init Pipe
    pipe_ = pipeIn;
    pipe_->InitBuffer(inQueueDy, 3, td_->gammaBetaMfactor * NfactorBlockAligned * sizeof(float));
    pipe_->InitBuffer(inQueueX, 3, td_->gammaBetaMfactor * NfactorBlockAligned * sizeof(float));
    pipe_->InitBuffer(inQueueParam, 2, MfactorBlockAligned * sizeof(float));
    pipe_->InitBuffer(outQueueSum, 2, NfactorBlockAligned * sizeof(float));
    pipe_->InitBuffer(cacheBuffer0, CacheBufferCount * NfactorBlockAligned * sizeof(float));
    pipe_->InitBuffer(cacheBuffer1, CacheBufferCount * NfactorBlockAligned * sizeof(float));
    pipe_->InitBuffer(tempBuffer, NfactorBlockAligned * sizeof(float));
    pipe_->InitBuffer(reduceSumTempBuffer, 8 * NfactorBlockAligned * sizeof(float));
}

template <typename T>
__aicore__ inline void LayerNormGradV3RecomputeGammaBeta<T>::Process()
{
    // Process
    if (!td_->pdbetaIsRequire && !td_->pdgammaIsRequire) {
        return;
    }

    if (GetBlockIdx() >= td_->gammaBetaBlockDim) {
        return;
    }
    tempTensor = tempBuffer.Get<float>();
    cacheTensor0 = cacheBuffer0.Get<float>();
    cacheTensor1 = cacheBuffer1.Get<float>();
    reduceSumTempTensor = reduceSumTempBuffer.Get<float>();

    // Process Main
    PipeBarrier<PIPE_ALL>();
    for (int64_t ni = 0; ni < Nloop; ++ni) {
        Prologue();
        for (int64_t basicBlockIdx = 0; basicBlockIdx < BasicBlockLoop; ++basicBlockIdx) {
            ProcessMainBlock(ni, basicBlockIdx, td_->gammaBetaMfactor, td_->gammaBetaNfactor);
            if (basicBlockIdx < MainFoldCount) {
                ProcessFoldBlock(ni, basicBlockIdx, td_->gammaBetaMfactor, td_->gammaBetaNfactor);
            } else if (basicBlockIdx == MainFoldCount && Mtail > 0) {
                ProcessFoldBlock(ni, basicBlockIdx, Mtail, td_->gammaBetaNfactor);
            }
            ProcessSummation(ni, basicBlockIdx, td_->gammaBetaMfactor, td_->gammaBetaNfactor);
        }
        if (BasicBlockLoop == 0) {
            if (td_->row == td_->gammaBetaMfactor) {
                ProcessMainBlock(ni, 0, td_->gammaBetaMfactor, td_->gammaBetaNfactor);
                ProcessSummation(ni, 0, td_->gammaBetaMfactor, td_->gammaBetaNfactor);
            } else {
                ProcessMainBlock(ni, 0, Mtail, td_->gammaBetaNfactor);
                ProcessSummation(ni, 0, Mtail, td_->gammaBetaNfactor);
            }
        }
        Epilogue(ni * td_->gammaBetaNfactor, td_->gammaBetaNfactor);
    }

    // Process Tail
    if (Ntail > 0) {
        Prologue();
        for (int64_t basicBlockIdx = 0; basicBlockIdx < BasicBlockLoop; ++basicBlockIdx) {
            ProcessMainBlock(Nloop, basicBlockIdx, td_->gammaBetaMfactor, Ntail);
            if (basicBlockIdx < MainFoldCount) {
                ProcessFoldBlock(Nloop, basicBlockIdx, td_->gammaBetaMfactor, Ntail);
            } else if (basicBlockIdx == MainFoldCount && Mtail > 0) {
                ProcessFoldBlock(Nloop, basicBlockIdx, Mtail, Ntail);
            }
            ProcessSummation(Nloop, basicBlockIdx, td_->gammaBetaMfactor, Ntail);
        }
        if (BasicBlockLoop == 0) {
            if (td_->row == td_->gammaBetaMfactor) {
                ProcessMainBlock(Nloop, 0, td_->gammaBetaMfactor, Ntail);
                ProcessSummation(Nloop, 0, td_->gammaBetaMfactor, Ntail);
            } else {
                ProcessMainBlock(Nloop, 0, Mtail, Ntail);
                ProcessSummation(Nloop, 0, Mtail, Ntail);
            }
        }
        Epilogue(Nloop * td_->gammaBetaNfactor, Ntail);
    }
}

template <typename T>
__aicore__ inline void LayerNormGradV3RecomputeGammaBeta<T>::Prologue()
{
    // Prologue
    if (td_->pdbetaIsRequire) {
        beta_ = outQueueSum.template AllocTensor<float>();
    }

    if (td_->pdgammaIsRequire) {
        gamma_ = outQueueSum.template AllocTensor<float>();
    }
}

template <typename T>
__aicore__ inline void LayerNormGradV3RecomputeGammaBeta<T>::Epilogue(const int64_t offset, const int64_t extent)
{
    // Epilogue
    if (td_->pdbetaIsRequire) {
        CopyUB2UB(beta_, cacheTensor0[ResultCacheID * NfactorBlockAligned], extent);
        outQueueSum.EnQue(beta_);
        beta_ = outQueueSum.template DeQue<float>();
        CopyOut(pdBetaOutTensorGM[offset], beta_, extent);
        outQueueSum.FreeTensor(beta_);
    }

    if (td_->pdgammaIsRequire) {
        CopyUB2UB(gamma_, cacheTensor1[ResultCacheID * NfactorBlockAligned], extent);
        outQueueSum.EnQue(gamma_);
        gamma_ = outQueueSum.template DeQue<float>();
        CopyOut(pdGammaOutTensorGM[offset], gamma_, extent);
        outQueueSum.FreeTensor(gamma_);
    }
}

template <typename T>
__aicore__ inline void LayerNormGradV3RecomputeGammaBeta<T>::ProcessMainBlock(
    const int64_t ni, const int64_t basicBlockIdx, const int64_t mfactor, const int64_t nfactor)
{
    // ProcessMainBlock
    int64_t offset = ni * td_->gammaBetaNfactor + basicBlockIdx * td_->gammaBetaMfactor * td_->col;
    dyMain_ = inQueueDy.template AllocTensor<float>();
    if constexpr (IsSameType<T, float>::value) {
        CopyIn(dyMain_, dyInTensorGM[offset], mfactor, nfactor, NfactorBlockAligned, td_->col);
        inQueueDy.EnQue(dyMain_);
        dyMain_ = inQueueDy.template DeQue<float>();
    } else if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
        LocalTensor<T> castTempTensor = dyMain_.ReinterpretCast<T>()[NfactorBlockAligned];
        CopyIn(castTempTensor, dyInTensorGM[offset], mfactor, nfactor, 2 * NfactorBlockAligned, td_->col);
        inQueueDy.EnQue(dyMain_);
        dyMain_ = inQueueDy.template DeQue<float>();
        CastToFp32From<T>(dyMain_, castTempTensor, mfactor, nfactor, NfactorBlockAligned);
    }

    if (td_->pdgammaIsRequire) {
        xMain_ = inQueueX.template AllocTensor<float>();
        if constexpr (IsSameType<T, float>::value) {
            CopyIn(xMain_.ReinterpretCast<T>(), xInTensorGM[offset], mfactor, nfactor, NfactorBlockAligned, td_->col);
            inQueueX.EnQue(xMain_);
            xMain_ = inQueueX.template DeQue<float>();
        } else if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
            LocalTensor<T> castTempTensor = xMain_.ReinterpretCast<T>()[NfactorBlockAligned];
            CopyIn(castTempTensor, xInTensorGM[offset], mfactor, nfactor, 2 * NfactorBlockAligned, td_->col);
            inQueueX.EnQue(xMain_);
            xMain_ = inQueueX.template DeQue<float>();
            CastToFp32From<T>(xMain_, castTempTensor, mfactor, nfactor, NfactorBlockAligned);
        }

        offset = basicBlockIdx * td_->gammaBetaMfactor;
        rstd_ = inQueueParam.template AllocTensor<float>();
        CopyIn(rstd_, rstdInTensorGM[offset], mfactor);
        inQueueParam.EnQue(rstd_);
        rstd_ = inQueueParam.template DeQue<float>();

        mean_ = inQueueParam.template AllocTensor<float>();
        CopyIn(mean_, meanInTensorGM[offset], mfactor);
        inQueueParam.EnQue(mean_);
        mean_ = inQueueParam.template DeQue<float>();

        ComputeGamma(xMain_, dyMain_, xMain_, rstd_, mean_, mfactor, NfactorBlockAligned);
        inQueueParam.FreeTensor(rstd_);
        inQueueParam.FreeTensor(mean_);
        if (!td_->pdbetaIsRequire) {
            inQueueDy.FreeTensor(dyMain_);
        }
    }
}

template <typename T>
__aicore__ inline void LayerNormGradV3RecomputeGammaBeta<T>::ProcessFoldBlock(
    const int64_t ni, const int64_t basicBlockIdx, const int64_t mfactor, const int64_t nfactor)
{
    // ProcessFoldBlock
    int64_t offset = ni * td_->gammaBetaNfactor + (basicBlockIdx + BasicBlockLoop) * td_->gammaBetaMfactor * td_->col;
    LocalTensor<float> dyFold_ = inQueueDy.template AllocTensor<float>();
    if constexpr (IsSameType<T, float>::value) {
        CopyIn(dyFold_, dyInTensorGM[offset], mfactor, nfactor, NfactorBlockAligned, td_->col);
        inQueueDy.EnQue(dyFold_);
        dyFold_ = inQueueDy.template DeQue<float>();
    } else if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
        LocalTensor<T> castTempTensor = dyFold_.ReinterpretCast<T>()[NfactorBlockAligned];
        CopyIn(castTempTensor, dyInTensorGM[offset], mfactor, nfactor, 2 * NfactorBlockAligned, td_->col);
        inQueueDy.EnQue(dyFold_);
        dyFold_ = inQueueDy.template DeQue<float>();
        CastToFp32From<T>(dyFold_, castTempTensor, mfactor, nfactor, NfactorBlockAligned);
    }

    if (td_->pdbetaIsRequire) {
        VectorAdd(dyMain_, dyMain_, dyFold_, mfactor, nfactor, NfactorBlockAligned);
    }

    if (td_->pdgammaIsRequire) {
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

        offset = (basicBlockIdx + BasicBlockLoop) * td_->gammaBetaMfactor;
        LocalTensor<float> rstdFold_ = inQueueParam.template AllocTensor<float>();
        CopyIn(rstdFold_, rstdInTensorGM[offset], mfactor);
        inQueueParam.EnQue(rstdFold_);
        rstdFold_ = inQueueParam.template DeQue<float>();

        LocalTensor<float> meanFold_ = inQueueParam.template AllocTensor<float>();
        CopyIn(meanFold_, meanInTensorGM[offset], mfactor);
        inQueueParam.EnQue(meanFold_);
        meanFold_ = inQueueParam.template DeQue<float>();

        ComputeGamma(xFold_, dyFold_, xFold_, rstdFold_, meanFold_, mfactor, NfactorBlockAligned);
        inQueueParam.FreeTensor(rstdFold_);
        inQueueParam.FreeTensor(meanFold_);
        inQueueDy.FreeTensor(dyFold_);
        VectorAdd(xMain_, xMain_, xFold_, mfactor, nfactor, NfactorBlockAligned);
        inQueueX.FreeTensor(xFold_);
    } else {
        inQueueDy.FreeTensor(dyFold_);
    }
}

template <typename T>
__aicore__ inline void LayerNormGradV3RecomputeGammaBeta<T>::ProcessSummation(
    const int64_t ni, const int64_t basicBlockIdx, const int64_t mfactor, const int64_t nfactor)
{
    // ProcessSummation
    int64_t cacheID = GetCacheID(basicBlockIdx);
    if (td_->pdbetaIsRequire) {
        NlastReduceSum(tempTensor, dyMain_, reduceSumTempTensor, mfactor, NfactorBlockAligned, NfactorBlockAligned);
        inQueueDy.FreeTensor(dyMain_);
        UpdateCache(cacheTensor0, tempTensor, cacheID, NfactorBlockAligned, nfactor);
    }

    if (td_->pdgammaIsRequire) {
        NlastReduceSum(tempTensor, xMain_, reduceSumTempTensor, mfactor, NfactorBlockAligned, NfactorBlockAligned);
        inQueueX.FreeTensor(xMain_);
        UpdateCache(cacheTensor1, tempTensor, cacheID, NfactorBlockAligned, nfactor);
    }
}

template <typename T>
__aicore__ inline void LayerNormGradV3RecomputeGammaBeta<T>::ComputeGamma(
    const LocalTensor<float>& dstTensor, const LocalTensor<float>& dyTensor, const LocalTensor<float>& xTensor,
    const LocalTensor<float>& rstdTensor, const LocalTensor<float>& meanTensor, const int64_t rowSize,
    const int64_t colSize)
{
    // ComputeGamma
    int64_t colLength = colSize * sizeof(float);
    uint16_t outerLoopTimes = static_cast<uint16_t>(rowSize);
    uint16_t innerLoopTimes = CeilDiv(static_cast<int64_t>(colLength), static_cast<int64_t>(GetVRegSize()));
    uint32_t outerStride = NfactorBlockAligned;
    uint32_t innerStride = static_cast<uint32_t>(GetVRegSize() / sizeof(float));

    if (innerLoopTimes == 1) {
        __VEC_SCOPE__
        {
            __local_mem__ float* dst = (__local_mem__ float*)dstTensor.GetPhyAddr();
            __local_mem__ float* x = (__local_mem__ float*)xTensor.GetPhyAddr();
            __local_mem__ float* dy = (__local_mem__ float*)dyTensor.GetPhyAddr();
            __local_mem__ float* mean = (__local_mem__ float*)meanTensor.GetPhyAddr();
            __local_mem__ float* rstd = (__local_mem__ float*)rstdTensor.GetPhyAddr();
            for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                uint32_t count = static_cast<uint32_t>(colSize);
                AscendC::MicroAPI::RegTensor<float> meanReg;
                AscendC::MicroAPI::RegTensor<float> rstdReg;
                DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(meanReg, (__local_mem__ float*)mean + i);
                DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(rstdReg, (__local_mem__ float*)rstd + i);

                AscendC::MicroAPI::RegTensor<float> xReg;
                AscendC::MicroAPI::RegTensor<float> dyReg;
                AscendC::MicroAPI::MaskReg pMask;
                pMask = AscendC::MicroAPI::UpdateMask<float>(count);
                DataCopy(xReg, (__local_mem__ float*)x + i * outerStride + 0 * innerStride);
                Sub<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(xReg, xReg, meanReg, pMask);
                Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(xReg, xReg, rstdReg, pMask);
                DataCopy(dyReg, (__local_mem__ float*)dy + i * outerStride + 0 * innerStride);
                Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(xReg, xReg, dyReg, pMask);
                DataCopy((__local_mem__ float*)dst + i * outerStride + 0 * innerStride, xReg, pMask);
            }
        }
    } else {
        __VEC_SCOPE__
        {
            __local_mem__ float* dst = (__local_mem__ float*)dstTensor.GetPhyAddr();
            __local_mem__ float* x = (__local_mem__ float*)xTensor.GetPhyAddr();
            __local_mem__ float* dy = (__local_mem__ float*)dyTensor.GetPhyAddr();
            __local_mem__ float* mean = (__local_mem__ float*)meanTensor.GetPhyAddr();
            __local_mem__ float* rstd = (__local_mem__ float*)rstdTensor.GetPhyAddr();
            for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                uint32_t count = static_cast<uint32_t>(colSize);
                AscendC::MicroAPI::RegTensor<float> meanReg;
                AscendC::MicroAPI::RegTensor<float> rstdReg;
                DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(meanReg, (__local_mem__ float*)mean + i);
                DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(rstdReg, (__local_mem__ float*)rstd + i);

                AscendC::MicroAPI::RegTensor<float> xReg;
                AscendC::MicroAPI::RegTensor<float> dyReg;
                AscendC::MicroAPI::MaskReg pMask;
                for (uint16_t j = 0; j < innerLoopTimes; ++j) {
                    pMask = AscendC::MicroAPI::UpdateMask<float>(count);
                    DataCopy(xReg, (__local_mem__ float*)x + i * outerStride + j * innerStride);
                    Sub<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(xReg, xReg, meanReg, pMask);
                    Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(xReg, xReg, rstdReg, pMask);
                    DataCopy(dyReg, (__local_mem__ float*)dy + i * outerStride + j * innerStride);
                    Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(xReg, xReg, dyReg, pMask);
                    DataCopy((__local_mem__ float*)dst + i * outerStride + j * innerStride, xReg, pMask);
                }
            }
        }
    }
}
} // namespace LayerNormGradV3
#endif
