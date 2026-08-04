/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file layer_norm_grad_v3_transpose_regbase_impl.h
 * \brief Transpose RegBase backward kernel for LayerNormGradV3 (arch35/ascend950)
 */

#ifndef LAYER_NORM_GRAD_V3_TRANSPOSE_REGBASE_IMPL_
#define LAYER_NORM_GRAD_V3_TRANSPOSE_REGBASE_IMPL_
#include "layer_norm_grad_v3_api.h"
#include "layer_norm_grad_v3_base.h"

namespace LayerNormGradV3 {
using namespace AscendC;

template <typename T, typename U>
class LayerNormGradV3TransposeRegBaseBackward : public LayerNormGradV3Base {
public:
    __aicore__ inline LayerNormGradV3TransposeRegBaseBackward() : LayerNormGradV3Base(){};
    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR x, GM_ADDR rstd, GM_ADDR mean, GM_ADDR gamma, GM_ADDR pdX,
                                GM_ADDR workspace, const LayerNormGradV3TilingDataGroupedReduceBigM* tilingData,
                                TPipe* pipeIn);
    __aicore__ inline void Process();

private:
    __aicore__ inline void Prologue(const int64_t mi, const int64_t mfactor);
    __aicore__ inline void ProcessAllBlock(const int64_t mfactor);
    __aicore__ inline void CalcReduceSum(const int64_t mfactor);
    __aicore__ inline void ComputeDx(const int64_t mi, const int64_t mfactor);
    __aicore__ inline void Epilogue(const int64_t mi, const int64_t mfactor);
    template <typename T_TRANS>
    __aicore__ inline void DoPostTranspose(LocalTensor<T_TRANS>& dstTensor, LocalTensor<T_TRANS>& srcTensor,
                                           const int64_t mfactor);

private:
    const LayerNormGradV3TilingDataGroupedReduceBigM* __restrict td_;

    constexpr static int64_t TRANSPOSE_C0_SIZE = 16;
    constexpr static int64_t B32_ALIGN = 8;
    constexpr static int64_t B16_ALIGN = 16;

    int64_t M = 0;
    int64_t N = 0;
    int64_t NAlign = 0;
    int64_t MfactorBlockAligned = 0;
    int64_t blockFormer = 0;
    int64_t blockTail = 0;
    int64_t mLoopMain = 0;
    int64_t mLoopTail = 0;
    int64_t mTailMain = 0;
    int64_t mTailTail = 0;
    int64_t blockDim = 0;
    int64_t currentBlockFactor = 0;
    int64_t currentMLoop = 0;
    int64_t currentMTail = 0;
    float coefficient = 0.0f;

    GlobalTensor<T> dyInTensorGM;
    GlobalTensor<T> xInTensorGM;
    GlobalTensor<float> rstdInTensorGM;
    GlobalTensor<float> meanInTensorGM;
    GlobalTensor<U> gammaInTensorGM;
    GlobalTensor<T> pdXOutTensorGM;

    LocalTensor<float> mean_;
    LocalTensor<float> rstd_;
    LocalTensor<float> dyMain_;
    LocalTensor<float> xMain_;
    LocalTensor<float> sum1Main_;
    LocalTensor<float> sum2Main_;
    LocalTensor<float> gammaMain_;
    LocalTensor<float> sum1Tensor;
    LocalTensor<float> sum2Tensor;
    LocalTensor<T> dxOut_;
    LocalTensor<T> dxTransposed_;

    TPipe* pipe_;
    TQue<QuePosition::VECIN, 1> inQueueDy;
    TQue<QuePosition::VECIN, 1> inQueueX;
    TQue<QuePosition::VECIN, 2> inQueueParam;
    TQue<QuePosition::VECIN, 1> inQueueGamma;
    TQue<QuePosition::VECOUT, 1> outQueueDx;
    TBuf<> reduceTempBuffer;
    TBuf<> sumBuffer;
    TBuf<> transposeTmpBuffer;
};

template <typename T, typename U>
__aicore__ inline void LayerNormGradV3TransposeRegBaseBackward<T, U>::Init(
    GM_ADDR dy, GM_ADDR x, GM_ADDR rstd, GM_ADDR mean, GM_ADDR gamma, GM_ADDR pdX, GM_ADDR workspace,
    const LayerNormGradV3TilingDataGroupedReduceBigM* tilingData, TPipe* pipeIn)
{
    td_ = tilingData;
    M = td_->row;
    N = td_->col;
    NAlign = td_->transposeNfactorBlockAligned;
    MfactorBlockAligned = td_->transposeMfactorBlockAligned;
    blockFormer = td_->transposeBlockFormer;
    blockTail = td_->transposeBlockTail;
    mLoopMain = td_->transposeMLoopMain;
    mLoopTail = td_->transposeMLoopTail;
    mTailMain = td_->transposeMTailMain;
    mTailTail = td_->transposeMTailTail;
    blockDim = td_->transposeBlockDim;
    coefficient = td_->transposeCoefficient;

    int64_t blockIdx = GetBlockIdx();
    if (blockIdx < (blockDim - 1)) {
        currentBlockFactor = blockFormer;
        currentMLoop = mLoopMain;
        currentMTail = mTailMain;
    } else {
        currentBlockFactor = blockTail;
        currentMLoop = mLoopTail;
        currentMTail = mTailTail;
    }

    if (blockIdx >= blockDim) {
        return;
    }

    int64_t gmOffset = blockIdx * blockFormer * N;
    dyInTensorGM.SetGlobalBuffer((__gm__ T*)dy + gmOffset, currentBlockFactor * N);
    xInTensorGM.SetGlobalBuffer((__gm__ T*)x + gmOffset, currentBlockFactor * N);
    pdXOutTensorGM.SetGlobalBuffer((__gm__ T*)pdX + gmOffset, currentBlockFactor * N);

    int64_t paramOffset = blockIdx * blockFormer;
    rstdInTensorGM.SetGlobalBuffer((__gm__ float*)rstd + paramOffset, currentBlockFactor);
    meanInTensorGM.SetGlobalBuffer((__gm__ float*)mean + paramOffset, currentBlockFactor);
    gammaInTensorGM.SetGlobalBuffer((__gm__ U*)gamma, N);

    pipe_ = pipeIn;

    int64_t dyBufSize = NAlign * MfactorBlockAligned * sizeof(float);
    pipe_->InitBuffer(inQueueDy, 1, dyBufSize);
    pipe_->InitBuffer(inQueueX, 1, dyBufSize);
    pipe_->InitBuffer(outQueueDx, 1, dyBufSize);
    pipe_->InitBuffer(inQueueGamma, 1, NAlign * sizeof(float));
    int64_t paramBufSize = MfactorBlockAligned * sizeof(float);
    pipe_->InitBuffer(inQueueParam, 2, paramBufSize);
    pipe_->InitBuffer(reduceTempBuffer, dyBufSize);
    pipe_->InitBuffer(sumBuffer, 2 * paramBufSize);
    pipe_->InitBuffer(transposeTmpBuffer, dyBufSize);
}

template <typename T, typename U>
__aicore__ inline void LayerNormGradV3TransposeRegBaseBackward<T, U>::Process()
{
    if (GetBlockIdx() >= blockDim) {
        return;
    }

    LocalTensor<float> sumBufferTensor = sumBuffer.Get<float>();
    sum1Tensor = sumBufferTensor;
    sum2Tensor = sumBufferTensor[MfactorBlockAligned];

    int64_t totalMRounds = currentMLoop + (currentMTail > 0 ? 1 : 0);

    for (int64_t mi = 0; mi < totalMRounds; ++mi) {
        int64_t mfactor = (mi < currentMLoop) ? MfactorBlockAligned : currentMTail;

        Prologue(mi, mfactor);
        ProcessAllBlock(mfactor);
        CalcReduceSum(mfactor);
        ComputeDx(mi, mfactor);
        Epilogue(mi, mfactor);
    }
}

template <typename T, typename U>
__aicore__ inline void LayerNormGradV3TransposeRegBaseBackward<T, U>::Prologue(const int64_t mi,
                                                                                const int64_t mfactor)
{
    int64_t offset = mi * MfactorBlockAligned;

    mean_ = inQueueParam.template AllocTensor<float>();
    CopyIn(mean_, meanInTensorGM[offset], mfactor);
    inQueueParam.EnQue(mean_);
    mean_ = inQueueParam.template DeQue<float>();

    rstd_ = inQueueParam.template AllocTensor<float>();
    CopyIn(rstd_, rstdInTensorGM[offset], mfactor);
    inQueueParam.EnQue(rstd_);
    rstd_ = inQueueParam.template DeQue<float>();

    gammaMain_ = inQueueGamma.template AllocTensor<float>();
    if constexpr (IsSameType<U, float>::value) {
        CopyIn(gammaMain_.ReinterpretCast<U>(), gammaInTensorGM, N);
        inQueueGamma.EnQue(gammaMain_);
        gammaMain_ = inQueueGamma.template DeQue<float>();
    } else if constexpr (IsSameType<U, bfloat16_t>::value || IsSameType<U, half>::value) {
        LocalTensor<U> castTempTensor = gammaMain_.ReinterpretCast<U>();
        CopyIn(castTempTensor, gammaInTensorGM, N);
        inQueueGamma.EnQue(gammaMain_);
        gammaMain_ = inQueueGamma.template DeQue<float>();
        CastToFp32From<U>(gammaMain_, castTempTensor, N);
    }

    int64_t gmOffset = mi * MfactorBlockAligned * N;

    dyMain_ = inQueueDy.template AllocTensor<float>();
    if constexpr (IsSameType<T, float>::value) {
        CopyInTranspose<T>(dyMain_.ReinterpretCast<T>(), dyInTensorGM[gmOffset], mfactor, N, MfactorBlockAligned);
        inQueueDy.EnQue(dyMain_);
        dyMain_ = inQueueDy.template DeQue<float>();
    } else if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
        LocalTensor<T> castTempTensor = dyMain_.ReinterpretCast<T>()[MfactorBlockAligned];
        CopyInTranspose<T>(castTempTensor, dyInTensorGM[gmOffset], mfactor, N, 2 * MfactorBlockAligned);
        inQueueDy.EnQue(dyMain_);
        dyMain_ = inQueueDy.template DeQue<float>();
        CastToFp32From<T>(dyMain_, castTempTensor, NAlign, mfactor, MfactorBlockAligned);
    }

    xMain_ = inQueueX.template AllocTensor<float>();
    if constexpr (IsSameType<T, float>::value) {
        CopyInTranspose<T>(xMain_.ReinterpretCast<T>(), xInTensorGM[gmOffset], mfactor, N, MfactorBlockAligned);
        inQueueX.EnQue(xMain_);
        xMain_ = inQueueX.template DeQue<float>();
    } else if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
        LocalTensor<T> castTempTensor = xMain_.ReinterpretCast<T>()[MfactorBlockAligned];
        CopyInTranspose<T>(castTempTensor, xInTensorGM[gmOffset], mfactor, N, 2 * MfactorBlockAligned);
        inQueueX.EnQue(xMain_);
        xMain_ = inQueueX.template DeQue<float>();
        CastToFp32From<T>(xMain_, castTempTensor, NAlign, mfactor, MfactorBlockAligned);
    }
}

template <typename T, typename U>
__aicore__ inline void LayerNormGradV3TransposeRegBaseBackward<T, U>::ProcessAllBlock(const int64_t mfactor)
{
    LastBroadcastMul(dyMain_, dyMain_, gammaMain_, N, mfactor, MfactorBlockAligned);
    inQueueGamma.FreeTensor(gammaMain_);
    PipeBarrier<PIPE_V>();

    NormalizeTranspose(xMain_, xMain_, mean_, rstd_, N, mfactor, MfactorBlockAligned);
    PipeBarrier<PIPE_V>();

    VectorMul(xMain_, xMain_, dyMain_, N * MfactorBlockAligned);
    PipeBarrier<PIPE_V>();
}

template <typename T, typename U>
__aicore__ inline void LayerNormGradV3TransposeRegBaseBackward<T, U>::CalcReduceSum(const int64_t mfactor)
{
    uint32_t srcShape[2] = {static_cast<uint32_t>(N), static_cast<uint32_t>(MfactorBlockAligned)};
    AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, true>(sum1Tensor, dyMain_, srcShape, false);
    inQueueDy.FreeTensor(dyMain_);
    PipeBarrier<PIPE_V>();

    AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, true>(sum2Tensor, xMain_, srcShape, false);
    inQueueX.FreeTensor(xMain_);
    PipeBarrier<PIPE_V>();
}

template <typename T, typename U>
__aicore__ inline void LayerNormGradV3TransposeRegBaseBackward<T, U>::ComputeDx(const int64_t mi,
                                                                                const int64_t mfactor)
{
    int64_t gmOffset = mi * MfactorBlockAligned * N;

    dyMain_ = inQueueDy.template AllocTensor<float>();
    if constexpr (IsSameType<T, float>::value) {
        CopyInTranspose<T>(dyMain_.ReinterpretCast<T>(), dyInTensorGM[gmOffset], mfactor, N, MfactorBlockAligned);
        inQueueDy.EnQue(dyMain_);
        dyMain_ = inQueueDy.template DeQue<float>();
    } else if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
        LocalTensor<T> castTempTensor = dyMain_.ReinterpretCast<T>()[MfactorBlockAligned];
        CopyInTranspose<T>(castTempTensor, dyInTensorGM[gmOffset], mfactor, N, 2 * MfactorBlockAligned);
        inQueueDy.EnQue(dyMain_);
        dyMain_ = inQueueDy.template DeQue<float>();
        CastToFp32From<T>(dyMain_, castTempTensor, NAlign, mfactor, MfactorBlockAligned);
    }

    xMain_ = inQueueX.template AllocTensor<float>();
    if constexpr (IsSameType<T, float>::value) {
        CopyInTranspose<T>(xMain_.ReinterpretCast<T>(), xInTensorGM[gmOffset], mfactor, N, MfactorBlockAligned);
        inQueueX.EnQue(xMain_);
        xMain_ = inQueueX.template DeQue<float>();
    } else if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
        LocalTensor<T> castTempTensor = xMain_.ReinterpretCast<T>()[MfactorBlockAligned];
        CopyInTranspose<T>(castTempTensor, xInTensorGM[gmOffset], mfactor, N, 2 * MfactorBlockAligned);
        inQueueX.EnQue(xMain_);
        xMain_ = inQueueX.template DeQue<float>();
        CastToFp32From<T>(xMain_, castTempTensor, NAlign, mfactor, MfactorBlockAligned);
    }

    NormalizeTranspose(xMain_, xMain_, mean_, rstd_, N, mfactor, MfactorBlockAligned);
    PipeBarrier<PIPE_V>();

    gammaMain_ = inQueueGamma.template AllocTensor<float>();
    if constexpr (IsSameType<U, float>::value) {
        CopyIn(gammaMain_.ReinterpretCast<U>(), gammaInTensorGM, N);
        inQueueGamma.EnQue(gammaMain_);
        gammaMain_ = inQueueGamma.template DeQue<float>();
    } else if constexpr (IsSameType<U, bfloat16_t>::value || IsSameType<U, half>::value) {
        LocalTensor<U> castTempTensor = gammaMain_.ReinterpretCast<U>();
        CopyIn(castTempTensor, gammaInTensorGM, N);
        inQueueGamma.EnQue(gammaMain_);
        gammaMain_ = inQueueGamma.template DeQue<float>();
        CastToFp32From<U>(gammaMain_, castTempTensor, N);
    }

    dxOut_ = outQueueDx.template AllocTensor<T>();
    ComputeDxCommonTranspose<T>(dxOut_, dyMain_, xMain_, gammaMain_, sum1Tensor, sum2Tensor, rstd_, N, mfactor,
                                MfactorBlockAligned, N);

    inQueueDy.FreeTensor(dyMain_);
    inQueueX.FreeTensor(xMain_);
    inQueueGamma.FreeTensor(gammaMain_);

    outQueueDx.EnQue(dxOut_);
    dxOut_ = outQueueDx.template DeQue<T>();
}

template <typename T, typename U>
template <typename T_TRANS>
__aicore__ inline void LayerNormGradV3TransposeRegBaseBackward<T, U>::DoPostTranspose(
    LocalTensor<T_TRANS>& dstTensor, LocalTensor<T_TRANS>& srcTensor, const int64_t mfactor)
{
    constexpr static int64_t DATA_BLOCK_COUNT = 16;
    int64_t rTileBase;
    if constexpr (IsSameType<T_TRANS, float>::value) {
        rTileBase = B32_ALIGN;
    } else {
        rTileBase = B16_ALIGN;
    }

    int64_t rRepeartTimes = Arith::CeilDiv(NAlign, rTileBase);
    int64_t aRepeartTimes = Arith::CeilDiv(MfactorBlockAligned, static_cast<int64_t>(TRANSPOSE_C0_SIZE));

    for (int64_t i = 0; i < rRepeartTimes; i++) {
        TransDataTo5HDParams params;
        params.repeatTimes = aRepeartTimes;
        params.srcRepStride = (aRepeartTimes == 1) ? 0 : 1;
        if constexpr (IsSameType<T_TRANS, float>::value) {
            params.srcRepStride = (aRepeartTimes == 1) ? 0 : 2;
            params.dstRepStride = (aRepeartTimes == 1) ? 0 : (DATA_BLOCK_COUNT * rRepeartTimes);
            LocalTensor<T_TRANS> srcLocalList[DATA_BLOCK_COUNT];
            LocalTensor<T_TRANS> dstLocalList[DATA_BLOCK_COUNT];
            int64_t halfBlock = rTileBase;
            for (int64_t j = 0; j < halfBlock; j++) {
                int64_t srcOffset = rTileBase * MfactorBlockAligned * i + MfactorBlockAligned * j;
                srcLocalList[j] = srcTensor[srcOffset];
                srcLocalList[j + halfBlock] = srcTensor[srcOffset + halfBlock];
            }
            for (int64_t j = 0; j < halfBlock; j++) {
                int64_t dstOffset = rTileBase * i + halfBlock * rRepeartTimes * j;
                dstLocalList[j * 2] = dstTensor[dstOffset];
                dstLocalList[j * 2 + 1] = dstTensor[dstOffset + halfBlock * halfBlock * rRepeartTimes];
            }
            AscendC::TransDataTo5HD(dstLocalList, srcLocalList, params);
        } else {
            params.dstRepStride = (aRepeartTimes == 1) ? 0 : (rTileBase * rRepeartTimes);
            LocalTensor<T_TRANS> srcLocalList[DATA_BLOCK_COUNT];
            LocalTensor<T_TRANS> dstLocalList[DATA_BLOCK_COUNT];
            for (int64_t j = 0; j < DATA_BLOCK_COUNT; j++) {
                int64_t srcOffset = rTileBase * MfactorBlockAligned * i + MfactorBlockAligned * j;
                srcLocalList[j] = srcTensor[srcOffset];
            }
            for (int64_t j = 0; j < DATA_BLOCK_COUNT; j++) {
                int64_t dstOffset = rTileBase * i + NAlign * j;
                dstLocalList[j] = dstTensor[dstOffset];
            }
            AscendC::TransDataTo5HD<T_TRANS>(dstLocalList, srcLocalList, params);
        }
    }
}

template <typename T, typename U>
__aicore__ inline void LayerNormGradV3TransposeRegBaseBackward<T, U>::Epilogue(const int64_t mi,
                                                                                const int64_t mfactor)
{
    dxTransposed_ = transposeTmpBuffer.Get<T>();
    DoPostTranspose<T>(dxTransposed_, dxOut_, mfactor);
    PipeBarrier<PIPE_V>();

    int64_t gmOffset = mi * MfactorBlockAligned * N;
    CopyOut(pdXOutTensorGM[gmOffset], dxTransposed_, mfactor, N, N, NAlign);
    outQueueDx.FreeTensor(dxOut_);
}

} // namespace LayerNormGradV3
#endif // LAYER_NORM_GRAD_V3_TRANSPOSE_REGBASE_IMPL_
