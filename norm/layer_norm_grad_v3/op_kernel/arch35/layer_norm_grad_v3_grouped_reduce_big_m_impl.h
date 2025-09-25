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
 * \file layer_norm_grad_v3_grouped_reduce_big_m_impl.h
 * \brief
 */

#ifndef LAYER_NORM_GRAD_V3_GROUPED_REDUCE_BIG_M_IMPL_
#define LAYER_NORM_GRAD_V3_GROUPED_REDUCE_BIG_M_IMPL_
#include "layer_norm_grad_v3_api.h"
#include "layer_norm_grad_v3_base.h"
#include "layer_norm_grad_v3_grouped_reduce.h"

namespace LayerNormGradV3 {
using namespace AscendC;

template <typename T>
__aicore__ inline void LayerNormGradV3GroupedReduceBigMGammaBeta<T>::Init(
    GM_ADDR dy, GM_ADDR x, GM_ADDR rstd, GM_ADDR mean, GM_ADDR pdGamma, GM_ADDR pdBeta, GM_ADDR workspace,
    const LayerNormGradV3TilingDataGroupedReduceBigM* tilingData, TPipe* pipeIn)
{
    constexpr static int64_t SINGLE_CORE_REDUCE_THRESHOLD = 64;
    td_ = tilingData;
    M = td_->row;
    N = td_->col;

    savedWorkspaceAddr = workspace;
    savedPdGammaAddr = pdGamma;
    savedPdBetaAddr = pdBeta;

    // 1. Calculate usable blocks (avoid under-utilizing cores)
    const int64_t minBlocks = 1;             // Always use at least 1 block
    const int64_t maxBlocks = GetBlockNum(); // Hardware max blocks
    const int64_t blocksNeeded = Arith::CeilDiv(M, SINGLE_CORE_REDUCE_THRESHOLD);
    const int64_t usableBlocks = Arith::Max(minBlocks, Arith::Min(blocksNeeded, maxBlocks));
    gammaBetaBlockDim = usableBlocks;

    if (GetBlockIdx() >= gammaBetaBlockDim) {
        return;
    }

    // 2. Calculate m-per-block (round-robin distribution)
    const int64_t mPerBlock = M / usableBlocks;
    const int64_t remainder = M % usableBlocks;

    // 3. Assign to current block (core)
    const int64_t startM = (GetBlockIdx() * mPerBlock) + Arith::Min(GetBlockIdx(), remainder);
    const int64_t mToProcess = mPerBlock + (GetBlockIdx() < remainder ? 1 : 0);

    M = mToProcess;

    MainBlockCount = 1;
    TailBlockCount = 0;
    TailBlockFactor = 0;
    Nloop = Arith::FloorDiv(N, gammaBetaNfactor);
    Ntail = N - Nloop * gammaBetaNfactor;

    Mloop = FloorDiv(M, gammaBetaMfactor);
    MTotalLoop = CeilDiv(M, gammaBetaMfactor);
    Mtail = M - Mloop * gammaBetaMfactor;
    BasicBlockLoop = FindNearestPower2(MTotalLoop);
    MainFoldCount = Mloop - BasicBlockLoop;

    if (BasicBlockLoop == 0) {
        CacheBufferCount = 1;
        ResultCacheID = 0;
    } else {
        CacheBufferCount = 64 - clz(BasicBlockLoop);
        ResultCacheID = GetCacheID(BasicBlockLoop - 1);
    }

    NfactorBlockAligned =
        Aligned(static_cast<int64_t>(gammaBetaNfactor * sizeof(float)), static_cast<int64_t>(GetUbBlockSize())) /
        sizeof(float);
    MfactorBlockAligned =
        Aligned(static_cast<int64_t>(gammaBetaMfactor * sizeof(float)), static_cast<int64_t>(GetUbBlockSize())) /
        sizeof(float);

    // Init GM Tensor
    dyInTensorGM.SetGlobalBuffer((__gm__ T*)dy + startM * N);
    xInTensorGM.SetGlobalBuffer((__gm__ T*)x + startM * N);
    rstdInTensorGM.SetGlobalBuffer((__gm__ float*)rstd + startM);
    meanInTensorGM.SetGlobalBuffer((__gm__ float*)mean + startM);
    pdGammaOutTensorGM.SetGlobalBuffer((__gm__ float*)workspace + GetBlockIdx() * N);
    pdBetaOutTensorGM.SetGlobalBuffer((__gm__ float*)workspace + gammaBetaBlockDim * N + GetBlockIdx() * N);

    // Init Pipe
    pipe_ = pipeIn;
    pipe_->InitBuffer(inQueueDy, 3, gammaBetaMfactor * NfactorBlockAligned * sizeof(float));
    pipe_->InitBuffer(inQueueX, 3, gammaBetaMfactor * NfactorBlockAligned * sizeof(float));
    pipe_->InitBuffer(inQueueParam, 2, MfactorBlockAligned * sizeof(float));
    pipe_->InitBuffer(outQueueSum, 2, NfactorBlockAligned * sizeof(float));
    pipe_->InitBuffer(cacheBuffer0, CacheBufferCount * NfactorBlockAligned * sizeof(float));
    pipe_->InitBuffer(cacheBuffer1, CacheBufferCount * NfactorBlockAligned * sizeof(float));
    pipe_->InitBuffer(tempBuffer, NfactorBlockAligned * sizeof(float));
    pipe_->InitBuffer(reduceSumTempBuffer, 8 * NfactorBlockAligned * sizeof(float));
}

template <typename T>
__aicore__ inline void LayerNormGradV3GroupedReduceBigMGammaBeta<T>::Process()
{
    if (!td_->pdbetaIsRequire && !td_->pdgammaIsRequire) {
        return;
    }

    if (GetBlockIdx() < gammaBetaBlockDim) {
        tempTensor = tempBuffer.Get<float>();
        cacheTensor0 = cacheBuffer0.Get<float>();
        cacheTensor1 = cacheBuffer1.Get<float>();
        reduceSumTempTensor = reduceSumTempBuffer.Get<float>();

        // Process Main
        PipeBarrier<PIPE_ALL>();
        for (int64_t ni = 0; ni < Nloop; ++ni) {
            Prologue();
            for (int64_t basicBlockIdx = 0; basicBlockIdx < BasicBlockLoop; ++basicBlockIdx) {
                ProcessMainBlock(ni, basicBlockIdx, gammaBetaMfactor, gammaBetaNfactor);
                if (basicBlockIdx < MainFoldCount) {
                    ProcessFoldBlock(ni, basicBlockIdx, gammaBetaMfactor, gammaBetaNfactor);
                } else if (basicBlockIdx == MainFoldCount && Mtail > 0) {
                    ProcessFoldBlock(ni, basicBlockIdx, Mtail, gammaBetaNfactor);
                }
                ProcessSummation(ni, basicBlockIdx, gammaBetaMfactor, gammaBetaNfactor);
            }
            if (BasicBlockLoop == 0) {
                if (M == gammaBetaMfactor) {
                    ProcessMainBlock(ni, 0, gammaBetaMfactor, gammaBetaNfactor);
                    ProcessSummation(ni, 0, gammaBetaMfactor, gammaBetaNfactor);
                } else {
                    ProcessMainBlock(ni, 0, Mtail, gammaBetaNfactor);
                    ProcessSummation(ni, 0, Mtail, gammaBetaNfactor);
                }
            }
            Epilogue(ni * gammaBetaNfactor, gammaBetaNfactor);
        }

        // Process Tail
        if (Ntail > 0) {
            Prologue();
            for (int64_t basicBlockIdx = 0; basicBlockIdx < BasicBlockLoop; ++basicBlockIdx) {
                ProcessMainBlock(Nloop, basicBlockIdx, gammaBetaMfactor, Ntail);
                if (basicBlockIdx < MainFoldCount) {
                    ProcessFoldBlock(Nloop, basicBlockIdx, gammaBetaMfactor, Ntail);
                } else if (basicBlockIdx == MainFoldCount && Mtail > 0) {
                    ProcessFoldBlock(Nloop, basicBlockIdx, Mtail, Ntail);
                }
                ProcessSummation(Nloop, basicBlockIdx, gammaBetaMfactor, Ntail);
            }
            if (BasicBlockLoop == 0) {
                if (M == gammaBetaMfactor) {
                    ProcessMainBlock(Nloop, 0, gammaBetaMfactor, Ntail);
                    ProcessSummation(Nloop, 0, gammaBetaMfactor, Ntail);
                } else {
                    ProcessMainBlock(Nloop, 0, Mtail, Ntail);
                    ProcessSummation(Nloop, 0, Mtail, Ntail);
                }
            }
            Epilogue(Nloop * gammaBetaNfactor, Ntail);
        }
    }

    SyncAll();

    if (GetBlockIdx() == 0) {
        PipeBarrier<PIPE_ALL>();
        postXInTensorGM.SetGlobalBuffer((__gm__ float*)savedWorkspaceAddr + GetBlockIdx() * N);
        postDyInTensorGM.SetGlobalBuffer((__gm__ float*)savedWorkspaceAddr + gammaBetaBlockDim * N + GetBlockIdx() * N);
        pdGammaOutTensorGM.SetGlobalBuffer((__gm__ float*)savedPdGammaAddr);
        pdBetaOutTensorGM.SetGlobalBuffer((__gm__ float*)savedPdBetaAddr);

        M = gammaBetaBlockDim;
        Mloop = FloorDiv(M, gammaBetaMfactor);
        MTotalLoop = CeilDiv(M, gammaBetaMfactor);
        Mtail = M - Mloop * gammaBetaMfactor;
        BasicBlockLoop = FindNearestPower2(MTotalLoop);
        MainFoldCount = Mloop - BasicBlockLoop;

        if (BasicBlockLoop == 0) {
            CacheBufferCount = 1;
            ResultCacheID = 0;
        } else {
            CacheBufferCount = 64 - clz(BasicBlockLoop);
            ResultCacheID = GetCacheID(BasicBlockLoop - 1);
        }

        NfactorBlockAligned =
            Aligned(static_cast<int64_t>(gammaBetaNfactor * sizeof(float)), static_cast<int64_t>(GetUbBlockSize())) /
            sizeof(float);
        MfactorBlockAligned =
            Aligned(static_cast<int64_t>(gammaBetaMfactor * sizeof(float)), static_cast<int64_t>(GetUbBlockSize())) /
            sizeof(float);

        // Process Main
        for (int64_t ni = 0; ni < Nloop; ++ni) {
            Prologue();
            for (int64_t basicBlockIdx = 0; basicBlockIdx < BasicBlockLoop; ++basicBlockIdx) {
                PostProcessMainBlock(ni, basicBlockIdx, gammaBetaMfactor, gammaBetaNfactor);
                if (basicBlockIdx < MainFoldCount) {
                    PostProcessFoldBlock(ni, basicBlockIdx, gammaBetaMfactor, gammaBetaNfactor);
                } else if (basicBlockIdx == MainFoldCount && Mtail > 0) {
                    PostProcessFoldBlock(ni, basicBlockIdx, Mtail, gammaBetaNfactor);
                }
                ProcessSummation(ni, basicBlockIdx, gammaBetaMfactor, gammaBetaNfactor);
            }
            if (BasicBlockLoop == 0) {
                if (M == gammaBetaMfactor) {
                    PostProcessMainBlock(ni, 0, gammaBetaMfactor, gammaBetaNfactor);
                    ProcessSummation(ni, 0, gammaBetaMfactor, gammaBetaNfactor);
                } else {
                    PostProcessMainBlock(ni, 0, Mtail, gammaBetaNfactor);
                    ProcessSummation(ni, 0, Mtail, gammaBetaNfactor);
                }
            }
            Epilogue(ni * gammaBetaNfactor, gammaBetaNfactor);
        }

        // Process Tail
        if (Ntail > 0) {
            Prologue();
            for (int64_t basicBlockIdx = 0; basicBlockIdx < BasicBlockLoop; ++basicBlockIdx) {
                PostProcessMainBlock(Nloop, basicBlockIdx, gammaBetaMfactor, Ntail);
                if (basicBlockIdx < MainFoldCount) {
                    PostProcessFoldBlock(Nloop, basicBlockIdx, gammaBetaMfactor, Ntail);
                } else if (basicBlockIdx == MainFoldCount && Mtail > 0) {
                    PostProcessFoldBlock(Nloop, basicBlockIdx, Mtail, Ntail);
                }
                ProcessSummation(Nloop, basicBlockIdx, gammaBetaMfactor, Ntail);
            }
            if (BasicBlockLoop == 0) {
                if (M == gammaBetaMfactor) {
                    PostProcessMainBlock(Nloop, 0, gammaBetaMfactor, Ntail);
                    ProcessSummation(Nloop, 0, gammaBetaMfactor, Ntail);
                } else {
                    PostProcessMainBlock(Nloop, 0, Mtail, Ntail);
                    ProcessSummation(Nloop, 0, Mtail, Ntail);
                }
            }
            Epilogue(Nloop * gammaBetaNfactor, Ntail);
        }
    }
}

template <typename T>
__aicore__ inline void LayerNormGradV3GroupedReduceBigMGammaBeta<T>::Prologue()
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
__aicore__ inline void LayerNormGradV3GroupedReduceBigMGammaBeta<T>::Epilogue(
    const int64_t offset, const int64_t extent)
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
__aicore__ inline void LayerNormGradV3GroupedReduceBigMGammaBeta<T>::ProcessMainBlock(
    const int64_t ni, const int64_t basicBlockIdx, const int64_t mfactor, const int64_t nfactor)
{
    // ProcessMainBlock
    int64_t offset = ni * gammaBetaNfactor + basicBlockIdx * gammaBetaMfactor * N;
    dyMain_ = inQueueDy.template AllocTensor<float>();
    if constexpr (IsSameType<T, float>::value) {
        CopyIn(dyMain_, dyInTensorGM[offset], mfactor, nfactor, NfactorBlockAligned, N);
        inQueueDy.EnQue(dyMain_);
        dyMain_ = inQueueDy.template DeQue<float>();
    } else if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
        LocalTensor<T> castTempTensor = dyMain_.ReinterpretCast<T>()[NfactorBlockAligned];
        CopyIn(castTempTensor, dyInTensorGM[offset], mfactor, nfactor, 2 * NfactorBlockAligned, N);
        inQueueDy.EnQue(dyMain_);
        dyMain_ = inQueueDy.template DeQue<float>();
        CastToFp32From<T>(dyMain_, castTempTensor, mfactor, nfactor, NfactorBlockAligned);
    }

    if (td_->pdgammaIsRequire) {
        xMain_ = inQueueX.template AllocTensor<float>();
        if constexpr (IsSameType<T, float>::value) {
            CopyIn(xMain_.ReinterpretCast<T>(), xInTensorGM[offset], mfactor, nfactor, NfactorBlockAligned, N);
            inQueueX.EnQue(xMain_);
            xMain_ = inQueueX.template DeQue<float>();
        } else if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
            LocalTensor<T> castTempTensor = xMain_.ReinterpretCast<T>()[NfactorBlockAligned];
            CopyIn(castTempTensor, xInTensorGM[offset], mfactor, nfactor, 2 * NfactorBlockAligned, N);
            inQueueX.EnQue(xMain_);
            xMain_ = inQueueX.template DeQue<float>();
            CastToFp32From<T>(xMain_, castTempTensor, mfactor, nfactor, NfactorBlockAligned);
        }

        offset = basicBlockIdx * gammaBetaMfactor;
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
__aicore__ inline void LayerNormGradV3GroupedReduceBigMGammaBeta<T>::ProcessFoldBlock(
    const int64_t ni, const int64_t basicBlockIdx, const int64_t mfactor, const int64_t nfactor)
{
    // ProcessFoldBlock
    int64_t offset = ni * gammaBetaNfactor + (basicBlockIdx + BasicBlockLoop) * gammaBetaMfactor * N;
    LocalTensor<float> dyFold_ = inQueueDy.template AllocTensor<float>();
    if constexpr (IsSameType<T, float>::value) {
        CopyIn(dyFold_, dyInTensorGM[offset], mfactor, nfactor, NfactorBlockAligned, N);
        inQueueDy.EnQue(dyFold_);
        dyFold_ = inQueueDy.template DeQue<float>();
    } else if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
        LocalTensor<T> castTempTensor = dyFold_.ReinterpretCast<T>()[NfactorBlockAligned];
        CopyIn(castTempTensor, dyInTensorGM[offset], mfactor, nfactor, 2 * NfactorBlockAligned, N);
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
            CopyIn(xFold_.ReinterpretCast<T>(), xInTensorGM[offset], mfactor, nfactor, NfactorBlockAligned, N);
            inQueueX.EnQue(xFold_);
            xFold_ = inQueueX.template DeQue<float>();
        } else if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
            LocalTensor<T> castTempTensor = xFold_.ReinterpretCast<T>()[NfactorBlockAligned];
            CopyIn(castTempTensor, xInTensorGM[offset], mfactor, nfactor, 2 * NfactorBlockAligned, N);
            inQueueX.EnQue(xFold_);
            xFold_ = inQueueX.template DeQue<float>();
            CastToFp32From<T>(xFold_, castTempTensor, mfactor, nfactor, NfactorBlockAligned);
        }

        offset = (basicBlockIdx + BasicBlockLoop) * gammaBetaMfactor;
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
__aicore__ inline void LayerNormGradV3GroupedReduceBigMGammaBeta<T>::ProcessSummation(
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
__aicore__ inline void LayerNormGradV3GroupedReduceBigMGammaBeta<T>::ComputeGamma(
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
            uint32_t count = static_cast<uint32_t>(colSize);
            AscendC::MicroAPI::MaskReg pMask;
            pMask = AscendC::MicroAPI::UpdateMask<float>(count);
            for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                AscendC::MicroAPI::RegTensor<float> meanReg;
                AscendC::MicroAPI::RegTensor<float> rstdReg;
                DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(meanReg, (__local_mem__ float*)mean + i);
                DataCopy<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(rstdReg, (__local_mem__ float*)rstd + i);

                AscendC::MicroAPI::RegTensor<float> xReg;
                AscendC::MicroAPI::RegTensor<float> dyReg;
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

template <typename T>
__aicore__ inline void LayerNormGradV3GroupedReduceBigMGammaBeta<T>::PostProcessMainBlock(
    const int64_t ni, const int64_t basicBlockIdx, const int64_t mfactor, const int64_t nfactor)
{
    // ProcessMainBlock
    int64_t offset = ni * gammaBetaNfactor + basicBlockIdx * gammaBetaMfactor * N;
    if (td_->pdbetaIsRequire) {
        dyMain_ = inQueueDy.template AllocTensor<float>();
        CopyIn(dyMain_, postDyInTensorGM[offset], mfactor, nfactor, NfactorBlockAligned, N);
        inQueueDy.EnQue(dyMain_);
        dyMain_ = inQueueDy.template DeQue<float>();
    }

    if (td_->pdgammaIsRequire) {
        xMain_ = inQueueX.template AllocTensor<float>();
        CopyIn(xMain_, postXInTensorGM[offset], mfactor, nfactor, NfactorBlockAligned, N);
        inQueueX.EnQue(xMain_);
        xMain_ = inQueueX.template DeQue<float>();
    }
}

template <typename T>
__aicore__ inline void LayerNormGradV3GroupedReduceBigMGammaBeta<T>::PostProcessFoldBlock(
    const int64_t ni, const int64_t basicBlockIdx, const int64_t mfactor, const int64_t nfactor)
{
    // ProcessFoldBlock
    int64_t offset = ni * gammaBetaNfactor + (basicBlockIdx + BasicBlockLoop) * gammaBetaMfactor * N;
    if (td_->pdbetaIsRequire) {
        LocalTensor<float> dyFold_ = inQueueDy.template AllocTensor<float>();
        CopyIn(dyFold_, postDyInTensorGM[offset], mfactor, nfactor, NfactorBlockAligned, N);
        inQueueDy.EnQue(dyFold_);
        dyFold_ = inQueueDy.template DeQue<float>();
        VectorAdd(dyMain_, dyMain_, dyFold_, mfactor, nfactor, NfactorBlockAligned);
        inQueueDy.FreeTensor(dyFold_);
    }

    if (td_->pdgammaIsRequire) {
        LocalTensor<float> xFold_ = inQueueX.template AllocTensor<float>();
        CopyIn(xFold_, postXInTensorGM[offset], mfactor, nfactor, NfactorBlockAligned, N);
        inQueueX.EnQue(xFold_);
        xFold_ = inQueueX.template DeQue<float>();
        VectorAdd(xMain_, xMain_, xFold_, mfactor, nfactor, NfactorBlockAligned);
        inQueueX.FreeTensor(xFold_);
    }
}

template <typename T, typename U>
__aicore__ inline void LayerNormGradV3GroupedReduceBigMBackward<T, U>::Init(
    GM_ADDR dy, GM_ADDR x, GM_ADDR rstd, GM_ADDR mean, GM_ADDR gamma, GM_ADDR pdX, GM_ADDR workspace,
    const LayerNormGradV3TilingDataGroupedReduceBigM* tilingData, TPipe* pipeIn)
{
    constexpr static int64_t SINGLE_CORE_REDUCE_THRESHOLD = 64;
    td_ = tilingData;
    M = td_->row;
    N = td_->col;

    backwardMainBlockFactor = Arith::CeilDiv(M, GetBlockNum());
    backwardBlockDim = Arith::CeilDiv(M, backwardMainBlockFactor);

    if (GetBlockIdx() >= backwardBlockDim) {
        return;
    }

    MainBlockCount = FloorDiv(M, backwardMainBlockFactor);
    TailBlockCount = backwardBlockDim - MainBlockCount;
    TailBlockFactor = M - MainBlockCount * backwardMainBlockFactor;

    if (GetBlockIdx() < MainBlockCount) {
        Mloop = Arith::FloorDiv(backwardMainBlockFactor, backwardMfactor);
        Mtail = backwardMainBlockFactor - Mloop * backwardMfactor;
        CurrentBlockFactor = backwardMainBlockFactor;
    } else {
        Mloop = Arith::FloorDiv(TailBlockFactor, backwardMfactor);
        Mtail = TailBlockFactor - Mloop * backwardMfactor;
        CurrentBlockFactor = TailBlockFactor;
    }
    Nloop = Arith::FloorDiv(N, backwardNfactor);
    NTotalLoop = Arith::CeilDiv(N, backwardNfactor);
    Ntail = N - Nloop * backwardNfactor;
    BasicBlockLoop = FindNearestPower2(NTotalLoop);
    MainFoldCount = Nloop - BasicBlockLoop;

    NfactorBlockAligned =
        Aligned(static_cast<int64_t>(backwardNfactor * sizeof(float)), static_cast<int64_t>(GetUbBlockSize())) /
        sizeof(float);
    MfactorBlockAligned =
        Aligned(static_cast<int64_t>(backwardMfactor * sizeof(float)), static_cast<int64_t>(GetUbBlockSize())) /
        sizeof(float);

    if (BasicBlockLoop == 0) {
        CacheBufferCount = 1;
        ResultCacheID = 0;
    } else {
        CacheBufferCount = 64 - clz(BasicBlockLoop);
        ResultCacheID = GetCacheID(BasicBlockLoop - 1);
    }

    // Init GM Tensor
    dyInTensorGM.SetGlobalBuffer((__gm__ T*)dy + GetBlockIdx() * backwardMainBlockFactor * N, CurrentBlockFactor * N);
    xInTensorGM.SetGlobalBuffer((__gm__ T*)x + GetBlockIdx() * backwardMainBlockFactor * N, CurrentBlockFactor * N);
    rstdInTensorGM.SetGlobalBuffer((__gm__ float*)rstd + GetBlockIdx() * backwardMainBlockFactor, CurrentBlockFactor);
    meanInTensorGM.SetGlobalBuffer((__gm__ float*)mean + GetBlockIdx() * backwardMainBlockFactor, CurrentBlockFactor);
    gammaInTensorGM.SetGlobalBuffer((__gm__ U*)gamma, N);
    pdXOutTensorGM.SetGlobalBuffer(
        (__gm__ T*)pdX + GetBlockIdx() * backwardMainBlockFactor * N, CurrentBlockFactor * N);
    // Init Pipe
    pipe_ = pipeIn;
    pipe_->InitBuffer(inQueueDy, 3, backwardMfactor * NfactorBlockAligned * sizeof(float));
    pipe_->InitBuffer(inQueueX, 3, backwardMfactor * NfactorBlockAligned * sizeof(float));
    pipe_->InitBuffer(inQueueParam, 4, MfactorBlockAligned * sizeof(float));
    pipe_->InitBuffer(inQueueGamma, 2, NfactorBlockAligned * sizeof(float));
    pipe_->InitBuffer(outQueueDx, 1, backwardMfactor * NfactorBlockAligned * sizeof(float));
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
__aicore__ inline void LayerNormGradV3GroupedReduceBigMBackward<T, U>::Process()

{
    if (!td_->pdxIsRequire) {
        return;
    }

    if (GetBlockIdx() >= backwardBlockDim) {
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
        Prologue(mi, backwardMfactor);
        for (int64_t basicBlockIdx = 0; basicBlockIdx < BasicBlockLoop; ++basicBlockIdx) {
            ProcessMainBlock(mi, basicBlockIdx, backwardMfactor, backwardNfactor);
            if (basicBlockIdx < MainFoldCount) {
                ProcessFoldBlock(mi, basicBlockIdx, backwardMfactor, backwardNfactor);
            } else if (basicBlockIdx == MainFoldCount && Ntail > 0) {
                ProcessFoldBlock(mi, basicBlockIdx, backwardMfactor, Ntail);
            }
            ProcessSummation(mi, basicBlockIdx, backwardMfactor, backwardNfactor);
        }

        if (BasicBlockLoop == 0) {
            if (N == backwardNfactor) {
                ProcessMainBlock(mi, 0, backwardMfactor, backwardNfactor);
                ProcessSummation(mi, 0, backwardMfactor, backwardNfactor);
            } else {
                ProcessMainBlock(mi, 0, backwardMfactor, Ntail);
                ProcessSummation(mi, 0, backwardMfactor, Ntail);
            }
        }

        for (int64_t ni = 0; ni < Nloop; ++ni) {
            ProcessX(mi, ni, backwardMfactor, backwardNfactor);
        }
        if (Ntail > 0) {
            ProcessX(mi, Nloop, backwardMfactor, Ntail);
        }
        Epilogue();
    }

    // Process Tail
    if (Mtail > 0) {
        Prologue(Mloop, Mtail);
        for (int64_t basicBlockIdx = 0; basicBlockIdx < BasicBlockLoop; ++basicBlockIdx) {
            ProcessMainBlock(Mloop, basicBlockIdx, Mtail, backwardNfactor);
            if (basicBlockIdx < MainFoldCount) {
                ProcessFoldBlock(Mloop, basicBlockIdx, Mtail, backwardNfactor);
            } else if (basicBlockIdx == MainFoldCount && Ntail > 0) {
                ProcessFoldBlock(Mloop, basicBlockIdx, Mtail, Ntail);
            }
            ProcessSummation(Mloop, basicBlockIdx, Mtail, backwardNfactor);
        }

        if (BasicBlockLoop == 0) {
            if (N == backwardNfactor) {
                ProcessMainBlock(Mloop, 0, Mtail, backwardNfactor);
                ProcessSummation(Mloop, 0, Mtail, backwardNfactor);
            } else {
                ProcessMainBlock(Mloop, 0, Mtail, Ntail);
                ProcessSummation(Mloop, 0, Mtail, Ntail);
            }
        }

        for (int64_t ni = 0; ni < Nloop; ++ni) {
            ProcessX(Mloop, ni, Mtail, backwardNfactor);
        }
        if (Ntail > 0) {
            ProcessX(Mloop, Nloop, Mtail, Ntail);
        }
        Epilogue();
    }
}

template <typename T, typename U>
__aicore__ inline void LayerNormGradV3GroupedReduceBigMBackward<T, U>::Prologue(const int64_t mi, const int64_t mfactor)
{
    // Prologue
    int64_t offset = mi * backwardMfactor;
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
__aicore__ inline void LayerNormGradV3GroupedReduceBigMBackward<T, U>::ProcessMainBlock(
    const int64_t mi, const int64_t basicBlockIdx, const int64_t mfactor, const int64_t nfactor)
{
    // Process Main Block
    int64_t offset = mi * backwardMfactor * N + basicBlockIdx * backwardNfactor;
    sum1Main_ = inQueueDy.template AllocTensor<float>();
    if constexpr (IsSameType<T, float>::value) {
        CopyIn(sum1Main_.ReinterpretCast<T>(), dyInTensorGM[offset], mfactor, nfactor, NfactorBlockAligned, N);
        inQueueDy.EnQue(sum1Main_);
        sum1Main_ = inQueueDy.template DeQue<float>();
    } else if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
        LocalTensor<T> castTempTensor = sum1Main_.ReinterpretCast<T>()[NfactorBlockAligned];
        CopyIn(castTempTensor, dyInTensorGM[offset], mfactor, nfactor, 2 * NfactorBlockAligned, N);
        inQueueDy.EnQue(sum1Main_);
        sum1Main_ = inQueueDy.template DeQue<float>();
        CastToFp32From<T>(sum1Main_, castTempTensor, mfactor, nfactor, NfactorBlockAligned);
    }

    offset = basicBlockIdx * backwardNfactor;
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

    offset = mi * backwardMfactor * N + basicBlockIdx * backwardNfactor;
    sum2Main_ = inQueueX.template AllocTensor<float>();
    if constexpr (IsSameType<T, float>::value) {
        CopyIn(sum2Main_.ReinterpretCast<T>(), xInTensorGM[offset], mfactor, nfactor, NfactorBlockAligned, N);
        inQueueX.EnQue(sum2Main_);
        sum2Main_ = inQueueX.template DeQue<float>();
    } else if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
        LocalTensor<T> castTempTensor = sum2Main_.ReinterpretCast<T>()[NfactorBlockAligned];
        CopyIn(castTempTensor, xInTensorGM[offset], mfactor, nfactor, 2 * NfactorBlockAligned, N);
        inQueueX.EnQue(sum2Main_);
        sum2Main_ = inQueueX.template DeQue<float>();
        CastToFp32From<T>(sum2Main_, castTempTensor, mfactor, nfactor, NfactorBlockAligned);
    }
    Normalize(sum2Main_, sum2Main_, mean_, rstd_, mfactor, NfactorBlockAligned);
    VectorMul(sum2Main_, sum2Main_, sum1Main_, mfactor * NfactorBlockAligned);
}

template <typename T, typename U>
__aicore__ inline void LayerNormGradV3GroupedReduceBigMBackward<T, U>::ProcessFoldBlock(
    const int64_t mi, const int64_t basicBlockIdx, const int64_t mfactor, const int64_t nfactor)
{
    // Process Fold Block
    int64_t offset = mi * backwardMfactor * N + (basicBlockIdx + BasicBlockLoop) * backwardNfactor;
    LocalTensor<float> dyFold_ = inQueueDy.template AllocTensor<float>();
    if constexpr (IsSameType<T, float>::value) {
        CopyIn(dyFold_.ReinterpretCast<T>(), dyInTensorGM[offset], mfactor, nfactor, NfactorBlockAligned, N);
        inQueueDy.EnQue(dyFold_);
        dyFold_ = inQueueDy.template DeQue<float>();
    } else if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
        LocalTensor<T> castTempTensor = dyFold_.ReinterpretCast<T>()[NfactorBlockAligned];
        CopyIn(castTempTensor, dyInTensorGM[offset], mfactor, nfactor, 2 * NfactorBlockAligned, N);
        inQueueDy.EnQue(dyFold_);
        dyFold_ = inQueueDy.template DeQue<float>();
        CastToFp32From<T>(dyFold_, castTempTensor, mfactor, nfactor, NfactorBlockAligned);
    }

    offset = (basicBlockIdx + BasicBlockLoop) * backwardNfactor;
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

    offset = mi * backwardMfactor * N + (basicBlockIdx + BasicBlockLoop) * backwardNfactor;
    LocalTensor<float> xFold_ = inQueueX.template AllocTensor<float>();
    if constexpr (IsSameType<T, float>::value) {
        CopyIn(xFold_.ReinterpretCast<T>(), xInTensorGM[offset], mfactor, nfactor, NfactorBlockAligned, N);
        inQueueX.EnQue(xFold_);
        xFold_ = inQueueX.template DeQue<float>();
    } else if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
        LocalTensor<T> castTempTensor = xFold_.ReinterpretCast<T>()[NfactorBlockAligned];
        CopyIn(castTempTensor, xInTensorGM[offset], mfactor, nfactor, 2 * NfactorBlockAligned, N);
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
__aicore__ inline void LayerNormGradV3GroupedReduceBigMBackward<T, U>::ProcessSummation(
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
__aicore__ inline void LayerNormGradV3GroupedReduceBigMBackward<T, U>::ProcessX(
    const int64_t mi, const int64_t ni, const int64_t mfactor, const int64_t nfactor)
{
    // Process X
    int64_t offset = mi * backwardMfactor * N + ni * backwardNfactor;
    LocalTensor<float> x_ = inQueueX.template AllocTensor<float>();
    if constexpr (IsSameType<T, float>::value) {
        CopyIn(x_.ReinterpretCast<T>(), xInTensorGM[offset], mfactor, nfactor, NfactorBlockAligned, N);
        inQueueX.EnQue(x_);
        x_ = inQueueX.template DeQue<float>();
    } else if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
        LocalTensor<T> castTempTensor = x_.ReinterpretCast<T>()[NfactorBlockAligned];
        CopyIn(castTempTensor, xInTensorGM[offset], mfactor, nfactor, 2 * NfactorBlockAligned, N);
        inQueueX.EnQue(x_);
        x_ = inQueueX.template DeQue<float>();
        CastToFp32From<T>(x_, castTempTensor, mfactor, nfactor, NfactorBlockAligned);
    }
    Normalize(x_, x_, mean_, rstd_, mfactor, NfactorBlockAligned);

    LocalTensor<float> dy_ = inQueueDy.template AllocTensor<float>();
    if constexpr (IsSameType<T, float>::value) {
        CopyIn(dy_.ReinterpretCast<T>(), dyInTensorGM[offset], mfactor, nfactor, NfactorBlockAligned, N);
        inQueueDy.EnQue(dy_);
        dy_ = inQueueDy.template DeQue<float>();
    } else if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
        LocalTensor<T> castTempTensor = dy_.ReinterpretCast<T>()[NfactorBlockAligned];
        CopyIn(castTempTensor, dyInTensorGM[offset], mfactor, nfactor, 2 * NfactorBlockAligned, N);
        inQueueDy.EnQue(dy_);
        dy_ = inQueueDy.template DeQue<float>();
        CastToFp32From<T>(dy_, castTempTensor, mfactor, nfactor, NfactorBlockAligned);
    }

    LocalTensor<float> gamma_ = inQueueGamma.template AllocTensor<float>();
    if constexpr (IsSameType<U, float>::value) {
        CopyIn(gamma_.ReinterpretCast<U>(), gammaInTensorGM[ni * backwardNfactor], nfactor);
        inQueueGamma.EnQue(gamma_);
        gamma_ = inQueueGamma.template DeQue<float>();
    } else if constexpr (IsSameType<U, bfloat16_t>::value || IsSameType<U, half>::value) {
        LocalTensor<U> castTempTensor = gamma_.ReinterpretCast<U>()[NfactorBlockAligned];
        CopyIn(castTempTensor, gammaInTensorGM[ni * backwardNfactor], nfactor);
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
        CopyOut(pdXOutTensorGM[offset], dx_.ReinterpretCast<T>(), mfactor, nfactor, N, 2 * NfactorBlockAligned);
    } else if constexpr (IsSameType<T, float>::value) {
        CopyOut(pdXOutTensorGM[offset], dx_.ReinterpretCast<T>(), mfactor, nfactor, N, NfactorBlockAligned);
    }
    outQueueDx.FreeTensor(dx_);
}

template <typename T, typename U>
__aicore__ inline void LayerNormGradV3GroupedReduceBigMBackward<T, U>::ComputeDx(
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
    float floatN = static_cast<float>(N);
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
__aicore__ inline void LayerNormGradV3GroupedReduceBigMBackward<T, U>::Epilogue()
{
    // Epilogue
    inQueueParam.FreeTensor(mean_);
    inQueueParam.FreeTensor(rstd_);
}

} // namespace LayerNormGradV3

#endif // LAYER_NORM_GRAD_V3_GROUPED_REDUCE_BIG_M_IMPL_
