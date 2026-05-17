/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Pei Haobo<@xiaopei-1>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file batch_normalization_grad.h
 * \brief BatchNormalizationGrad算子Kernel实现
 *
 * 计算公式：
 * xhat = (input - save_mean) * save_invstd
 * grad_input = weight * save_invstd / m * (m * grad_output - sum(grad_output) - xhat * sum(grad_output * xhat))
 * grad_weight = sum(grad_output * xhat)
 * grad_bias = sum(grad_output)
 */

#ifndef BATCH_NORMALIZATION_GRAD_H_
#define BATCH_NORMALIZATION_GRAD_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "batch_normalization_grad_tiling_data.h"
#include "batch_normalization_grad_tiling_key.h"

namespace NsBatchNormalizationGrad {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class KernelBatchNormalizationGrad {
public:
    __aicore__ inline KernelBatchNormalizationGrad() {}

    __aicore__ inline void Init(GM_ADDR grad_output, GM_ADDR input, GM_ADDR weight,
                                GM_ADDR bias, GM_ADDR save_mean, GM_ADDR save_invstd,
                                GM_ADDR grad_input, GM_ADDR grad_weight, GM_ADDR grad_bias,
                                GM_ADDR workspace, const BatchNormalizationGradTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline uint32_t GetGmIdx(uint32_t batch, uint32_t channel, uint32_t spatialOffset);
    __aicore__ inline float ReadScalar(GlobalTensor<T>& t, uint32_t idx);
    __aicore__ inline void CastToFloat(LocalTensor<float>& dst, LocalTensor<T>& src, uint32_t n);
    __aicore__ inline void CastFromFloat(LocalTensor<T>& dst, LocalTensor<float>& src, uint32_t n);
    __aicore__ inline void LoadBatch(LocalTensor<T>& gradOutLoc, LocalTensor<T>& inputLoc,
                                     uint32_t batchIdx, uint32_t ch);
    __aicore__ inline void AccumulateChannel(uint32_t ch, float saveMeanVal, float saveInvstdVal,
                                             float& sumG, float& sumGXhat);
    __aicore__ inline void WriteGradInput(uint32_t ch, float saveMeanVal, float saveInvstdVal,
                                          float weightVal, float gBar, float gXhatBar);
    __aicore__ inline void ProcessSingleCore();
    __aicore__ inline void ProcessMultiCore();
    __aicore__ inline void WriteWeightBiasAccum(LocalTensor<float>& accumLocal, uint32_t alignedCPC);

private:
    TPipe pipe;

    TQue<QuePosition::VECIN, BUFFER_NUM>  inQueueGradOut;
    TQue<QuePosition::VECIN, BUFFER_NUM>  inQueueInput;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueGradInput;

    TBuf<TPosition::VECCALC> gradOutFloatBuf;
    TBuf<TPosition::VECCALC> inputFloatBuf;
    TBuf<TPosition::VECCALC> xhatBuf;
    TBuf<TPosition::VECCALC> tmpBuf;
    TBuf<TPosition::VECCALC> tmp2Buf;
    TBuf<TPosition::VECCALC> reduceBuf;
    TBuf<TPosition::VECCALC> scalarBuf;
    TBuf<TPosition::VECCALC> accumBuf;

    GlobalTensor<T> gradOutputGm;
    GlobalTensor<T> inputGm;
    GlobalTensor<T> gradInputGm;
    GlobalTensor<T> weightGm;
    GlobalTensor<T> saveMeanGm;
    GlobalTensor<T> saveInvstdGm;
    GlobalTensor<T> gradWeightGm;
    GlobalTensor<T> gradBiasGm;
    GlobalTensor<float> workspaceGmWeight;
    GlobalTensor<float> workspaceGmBias;

    uint32_t channelStart = 0;
    uint32_t channelEnd = 0;
    uint32_t numChannelsPerCore = 0;
    uint32_t numChannels = 0;
    uint32_t numBatches = 0;
    uint32_t numSpatial = 0;
    float mFloat = 0.0f;
    uint32_t coreNum = 0;
    uint32_t channelsPerCore = 0;
    uint32_t tailChannels = 0;
    uint32_t blockSize = 0;
    uint32_t typeLength = 0;
    uint32_t elementsPerBlock = 0;
    uint32_t batchesPerTile = 0;
    uint32_t batchGroups = 0;
    uint32_t tailBatches = 0;
    uint32_t paddedSpatial = 0;
    uint32_t alignedMaxCPC = 0;
    bool needPerBatchLoad = false;
};

template <typename T>
__aicore__ inline void KernelBatchNormalizationGrad<T>::Init(
    GM_ADDR grad_output, GM_ADDR input, GM_ADDR weight,
    GM_ADDR bias, GM_ADDR save_mean, GM_ADDR save_invstd,
    GM_ADDR grad_input, GM_ADDR grad_weight, GM_ADDR grad_bias,
    GM_ADDR workspace, const BatchNormalizationGradTilingData* tilingData)
{
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");

    this->numChannels      = tilingData->numChannels;
    this->numBatches       = tilingData->numBatches;
    this->numSpatial       = tilingData->numSpatial;
    this->mFloat           = tilingData->mFloat;
    this->coreNum          = tilingData->coreNum;
    this->channelsPerCore  = tilingData->channelsPerCore;
    this->tailChannels     = tilingData->tailChannels;
    this->blockSize        = tilingData->blockSize;
    this->typeLength       = tilingData->typeLength;
    this->elementsPerBlock = tilingData->elementsPerBlock;
    this->batchesPerTile   = tilingData->batchesPerTile;
    this->batchGroups      = tilingData->batchGroups;
    this->tailBatches      = tilingData->tailBatches;
    this->paddedSpatial    = tilingData->paddedSpatial;
    this->needPerBatchLoad = (tilingData->needPerBatchLoad != 0);

    uint32_t coreIdx = AscendC::GetBlockIdx();
    if (coreIdx < this->tailChannels) {
        this->channelStart = coreIdx * (this->channelsPerCore + 1);
        this->channelEnd = this->channelStart + this->channelsPerCore + 1;
    } else if (coreIdx < this->coreNum) {
        this->channelStart = this->tailChannels * (this->channelsPerCore + 1) +
                             (coreIdx - this->tailChannels) * this->channelsPerCore;
        this->channelEnd = this->channelStart + this->channelsPerCore;
    } else {
        this->channelStart = 0;
        this->channelEnd = 0;
    }
    this->numChannelsPerCore = this->channelEnd - this->channelStart;

    uint32_t totalElements = this->numBatches * this->numChannels * this->numSpatial;
    gradOutputGm.SetGlobalBuffer((__gm__ T*)grad_output, totalElements);
    inputGm.SetGlobalBuffer((__gm__ T*)input, totalElements);
    gradInputGm.SetGlobalBuffer((__gm__ T*)grad_input, totalElements);
    weightGm.SetGlobalBuffer((__gm__ T*)weight, this->numChannels);
    saveMeanGm.SetGlobalBuffer((__gm__ T*)save_mean, this->numChannels);
    saveInvstdGm.SetGlobalBuffer((__gm__ T*)save_invstd, this->numChannels);
    gradWeightGm.SetGlobalBuffer((__gm__ T*)grad_weight, this->numChannels);
    gradBiasGm.SetGlobalBuffer((__gm__ T*)grad_bias, this->numChannels);

    if (this->coreNum > 1) {
        uint32_t maxCPC = this->channelsPerCore + (this->tailChannels > 0 ? 1 : 0);
        this->alignedMaxCPC = ((maxCPC + 7) / 8) * 8;
        uint32_t paddedWsCh = this->numChannels + this->alignedMaxCPC;
        workspaceGmWeight.SetGlobalBuffer((__gm__ float*)workspace, paddedWsCh);
        workspaceGmBias.SetGlobalBuffer((__gm__ float*)workspace + paddedWsCh, paddedWsCh);
    }

    // compute buffer sizes
    uint32_t perBatchAlignElems = ((this->numSpatial + this->elementsPerBlock - 1) / this->elementsPerBlock) * this->elementsPerBlock;
    uint32_t bufByteSize = ((perBatchAlignElems * sizeof(float) + 31) / 32) * 32;
    if (bufByteSize < 32) bufByteSize = 32;

    pipe.InitBuffer(inQueueGradOut, BUFFER_NUM, perBatchAlignElems * sizeof(T));
    pipe.InitBuffer(inQueueInput,   BUFFER_NUM, perBatchAlignElems * sizeof(T));
    pipe.InitBuffer(outQueueGradInput, BUFFER_NUM, perBatchAlignElems * sizeof(T));

    pipe.InitBuffer(gradOutFloatBuf, bufByteSize);
    pipe.InitBuffer(inputFloatBuf,   bufByteSize);
    pipe.InitBuffer(xhatBuf,         bufByteSize);
    pipe.InitBuffer(tmpBuf,          bufByteSize);
    pipe.InitBuffer(tmp2Buf,         bufByteSize);
    pipe.InitBuffer(reduceBuf,       bufByteSize);
    pipe.InitBuffer(scalarBuf,       8 * sizeof(float));

    if (this->coreNum > 1) {
        uint32_t accumElem = this->alignedMaxCPC * 2;
        uint32_t accumBytes = ((accumElem * sizeof(float) + 31) / 32) * 32;
        pipe.InitBuffer(accumBuf, accumBytes);
    }
}

template <typename T>
__aicore__ inline void KernelBatchNormalizationGrad<T>::Process()
{
    if (this->coreNum > 1) {
        ProcessMultiCore();
    } else {
        ProcessSingleCore();
    }
}

template <typename T>
__aicore__ inline uint32_t KernelBatchNormalizationGrad<T>::GetGmIdx(uint32_t batch, uint32_t channel, uint32_t spatialOffset)
{
    return batch * this->numChannels * this->numSpatial
         + channel * this->numSpatial
         + spatialOffset;
}

template <typename T>
__aicore__ inline float KernelBatchNormalizationGrad<T>::ReadScalar(GlobalTensor<T>& t, uint32_t idx)
{
    return static_cast<float>(t.GetValue(idx));
}

template <typename T>
__aicore__ inline void KernelBatchNormalizationGrad<T>::CastToFloat(LocalTensor<float>& dst, LocalTensor<T>& src, uint32_t n)
{
    if constexpr (Std::is_same<T, float>::value) {
        Adds(dst, src, 0.0f, n);
    } else {
        Cast(dst, src, RoundMode::CAST_NONE, n);
    }
}

template <typename T>
__aicore__ inline void KernelBatchNormalizationGrad<T>::CastFromFloat(LocalTensor<T>& dst, LocalTensor<float>& src, uint32_t n)
{
    if constexpr (Std::is_same<T, float>::value) {
        Adds(dst, src, 0.0f, n);
    } else {
        Cast(dst, src, RoundMode::CAST_NONE, n);
    }
}

template <typename T>
__aicore__ inline void KernelBatchNormalizationGrad<T>::LoadBatch(LocalTensor<T>& gradOutLoc, LocalTensor<T>& inputLoc,
                                                                  uint32_t batchIdx, uint32_t ch)
{
    uint32_t gmBaseB  = GetGmIdx(batchIdx, ch, 0);
    uint32_t blockLen = static_cast<uint32_t>(this->numSpatial * this->typeLength);
    int32_t  rightPad = static_cast<int32_t>(this->paddedSpatial - this->numSpatial);

    DataCopyExtParams cp{1, blockLen, 0, 0, 0};
    if (rightPad > 0) {
        DataCopyPadExtParams<T> pp{true, 0, static_cast<uint8_t>(rightPad), 0};
        DataCopyPad(gradOutLoc, gradOutputGm[gmBaseB], cp, pp);
        DataCopyPad(inputLoc,   inputGm[gmBaseB],       cp, pp);
    } else {
        DataCopyPadExtParams<T> pp{false, 0, 0, 0};
        DataCopyPad(gradOutLoc, gradOutputGm[gmBaseB], cp, pp);
        DataCopyPad(inputLoc,   inputGm[gmBaseB],       cp, pp);
    }
}

template <typename T>
__aicore__ inline void KernelBatchNormalizationGrad<T>::AccumulateChannel(uint32_t ch, float saveMeanVal, float saveInvstdVal,
                                                                          float& sumG, float& sumGXhat)
{
    sumG = 0.0f;
    sumGXhat = 0.0f;

    for (uint32_t grp = 0; grp < this->batchGroups; ++grp) {
        uint32_t numB = (grp == this->batchGroups - 1) ? this->tailBatches : this->batchesPerTile;
        uint32_t grpStart = grp * this->batchesPerTile;

        for (uint32_t b = 0; b < numB; ++b) {
            LocalTensor<T> gLoc = inQueueGradOut.AllocTensor<T>();
            LocalTensor<T> iLoc = inQueueInput.AllocTensor<T>();
            LoadBatch(gLoc, iLoc, grpStart + b, ch);
            inQueueGradOut.EnQue(gLoc);
            inQueueInput.EnQue(iLoc);

            LocalTensor<T> gDq = inQueueGradOut.DeQue<T>();
            LocalTensor<T> iDq = inQueueInput.DeQue<T>();

            LocalTensor<float> gFloat  = gradOutFloatBuf.Get<float>();
            LocalTensor<float> iFloat  = inputFloatBuf.Get<float>();
            LocalTensor<float> xhat     = xhatBuf.Get<float>();
            LocalTensor<float> t1       = tmpBuf.Get<float>();
            LocalTensor<float> reduceWs = reduceBuf.Get<float>();
            LocalTensor<float> scalar   = scalarBuf.Get<float>();

            CastToFloat(gFloat, gDq, this->numSpatial);
            CastToFloat(iFloat, iDq, this->numSpatial);

            Adds(xhat, iFloat, -saveMeanVal, this->numSpatial);
            Muls(xhat, xhat, saveInvstdVal, this->numSpatial);
            Mul(t1, gFloat, xhat, this->numSpatial);
            PipeBarrier<PIPE_V>();

            ReduceSum<float>(scalar, gFloat, reduceWs, this->numSpatial);
            PipeBarrier<PIPE_V>();
            sumG += scalar.GetValue(0);

            ReduceSum<float>(scalar, t1, reduceWs, this->numSpatial);
            PipeBarrier<PIPE_V>();
            sumGXhat += scalar.GetValue(0);

            inQueueGradOut.FreeTensor(gDq);
            inQueueInput.FreeTensor(iDq);
        }
    }
}

template <typename T>
__aicore__ inline void KernelBatchNormalizationGrad<T>::WriteGradInput(uint32_t ch, float saveMeanVal, float saveInvstdVal,
                                                                       float weightVal, float gBar, float gXhatBar)
{
    float weightInvstd = weightVal * saveInvstdVal;

    for (uint32_t grp = 0; grp < this->batchGroups; ++grp) {
        uint32_t numB = (grp == this->batchGroups - 1) ? this->tailBatches : this->batchesPerTile;
        uint32_t grpStart = grp * this->batchesPerTile;

        for (uint32_t b = 0; b < numB; ++b) {
            LocalTensor<T> gLoc = inQueueGradOut.AllocTensor<T>();
            LocalTensor<T> iLoc = inQueueInput.AllocTensor<T>();
            LoadBatch(gLoc, iLoc, grpStart + b, ch);
            inQueueGradOut.EnQue(gLoc);
            inQueueInput.EnQue(iLoc);

            LocalTensor<T> gDq = inQueueGradOut.DeQue<T>();
            LocalTensor<T> iDq = inQueueInput.DeQue<T>();

            LocalTensor<float> gFloat  = gradOutFloatBuf.Get<float>();
            LocalTensor<float> iFloat  = inputFloatBuf.Get<float>();
            LocalTensor<float> xhat     = xhatBuf.Get<float>();
            LocalTensor<float> t1       = tmpBuf.Get<float>();
            LocalTensor<float> scalar   = scalarBuf.Get<float>();

            CastToFloat(gFloat, gDq, this->numSpatial);
            CastToFloat(iFloat, iDq, this->numSpatial);

            // x_hat = (input - mean) * invstd
            Adds(xhat, iFloat, -saveMeanVal, this->numSpatial);
            Muls(xhat, xhat, saveInvstdVal, this->numSpatial);

            // t1 = grad_out - gBar - x_hat * gXhatBar
            Muls(t1, xhat, gXhatBar, this->numSpatial);
            Adds(t1, t1, gBar, this->numSpatial);
            Sub(t1, gFloat, t1, this->numSpatial);
            Muls(t1, t1, weightInvstd, this->numSpatial);
            PipeBarrier<PIPE_V>();

            // Output via TQue
            LocalTensor<T> dxLoc = outQueueGradInput.AllocTensor<T>();
            CastFromFloat(dxLoc, t1, this->numSpatial);
            outQueueGradInput.EnQue(dxLoc);

            // CopyOut
            LocalTensor<T> dxDq = outQueueGradInput.DeQue<T>();
            uint32_t gmBaseB = GetGmIdx(grpStart + b, ch, 0);
            DataCopyExtParams cp{1, static_cast<uint32_t>(this->numSpatial * this->typeLength), 0, 0, 0};
            DataCopyPad(gradInputGm[gmBaseB], dxDq, cp);
            outQueueGradInput.FreeTensor(dxDq);

            inQueueGradOut.FreeTensor(gDq);
            inQueueInput.FreeTensor(iDq);
        }
    }
}

template <typename T>
__aicore__ inline void KernelBatchNormalizationGrad<T>::ProcessSingleCore()
{
    for (uint32_t c = 0; c < this->numChannels; ++c) {
        float saveMeanVal   = ReadScalar(saveMeanGm, c);
        float saveInvstdVal = ReadScalar(saveInvstdGm, c);
        float weightVal     = ReadScalar(weightGm, c);

        float sumG = 0.0f, sumGXhat = 0.0f;
        AccumulateChannel(c, saveMeanVal, saveInvstdVal, sumG, sumGXhat);
        float gBar = sumG / this->mFloat;
        float gXhatBar = sumGXhat / this->mFloat;
        WriteGradInput(c, saveMeanVal, saveInvstdVal, weightVal, gBar, gXhatBar);

        gradWeightGm.SetValue(c, static_cast<T>(sumGXhat));
        gradBiasGm.SetValue(c, static_cast<T>(sumG));
    }
}

template <typename T>
__aicore__ inline void KernelBatchNormalizationGrad<T>::ProcessMultiCore()
{
    uint32_t alignedCPC = ((this->numChannelsPerCore + 7) / 8) * 8;
    LocalTensor<float> accumLocal = accumBuf.Get<float>();

    // Phase 1: accumulate per-channel
    for (uint32_t c = 0; c < this->numChannelsPerCore; ++c) {
        uint32_t ch = this->channelStart + c;
        float saveMeanVal   = ReadScalar(saveMeanGm, ch);
        float saveInvstdVal = ReadScalar(saveInvstdGm, ch);

        float sumG = 0.0f, sumGXhat = 0.0f;
        AccumulateChannel(ch, saveMeanVal, saveInvstdVal, sumG, sumGXhat);
        accumLocal.SetValue(c, sumGXhat);
        accumLocal.SetValue(alignedCPC + c, sumG);
    }
    for (uint32_t c = this->numChannelsPerCore; c < alignedCPC; ++c) {
        accumLocal.SetValue(c, 0.0f);
        accumLocal.SetValue(alignedCPC + c, 0.0f);
    }
    PipeBarrier<PIPE_V>();

    // Write weight/bias/workspace BEFORE SyncAll
    WriteWeightBiasAccum(accumLocal, alignedCPC);

    SyncAll();

    // Phase 2: write grad_input
    for (uint32_t c = 0; c < this->numChannelsPerCore; ++c) {
        uint32_t ch = this->channelStart + c;
        float saveMeanVal   = ReadScalar(saveMeanGm, ch);
        float saveInvstdVal = ReadScalar(saveInvstdGm, ch);
        float weightVal     = ReadScalar(weightGm, ch);
        float gXhatBar = workspaceGmWeight.GetValue(ch) / this->mFloat;
        float gBar     = workspaceGmBias.GetValue(ch) / this->mFloat;
        WriteGradInput(ch, saveMeanVal, saveInvstdVal, weightVal, gBar, gXhatBar);
    }
    SyncAll();
}

template <typename T>
__aicore__ inline void KernelBatchNormalizationGrad<T>::WriteWeightBiasAccum(LocalTensor<float>& accumLocal, uint32_t alignedCPC)
{
    // Use TQue buffers as temporary UB for DataCopyPad -> GM
    LocalTensor<T> tmpBuf = inQueueInput.AllocTensor<T>();
    for (uint32_t c = 0; c < this->numChannelsPerCore; ++c) {
        tmpBuf.SetValue(c, static_cast<T>(accumLocal.GetValue(c)));
    }
    for (uint32_t c = this->numChannelsPerCore; c < alignedCPC; ++c) {
        tmpBuf.SetValue(c, static_cast<T>(0.0f));
    }
    PipeBarrier<PIPE_V>();
    DataCopyExtParams cpW{1, static_cast<uint32_t>(this->numChannelsPerCore * this->typeLength), 0, 0, 0};
    DataCopyPad(gradWeightGm[this->channelStart], tmpBuf, cpW);
    PipeBarrier<PIPE_MTE3>();
    inQueueInput.FreeTensor(tmpBuf);

    tmpBuf = inQueueInput.AllocTensor<T>();
    for (uint32_t c = 0; c < this->numChannelsPerCore; ++c) {
        tmpBuf.SetValue(c, static_cast<T>(accumLocal.GetValue(alignedCPC + c)));
    }
    for (uint32_t c = this->numChannelsPerCore; c < alignedCPC; ++c) {
        tmpBuf.SetValue(c, static_cast<T>(0.0f));
    }
    PipeBarrier<PIPE_V>();
    DataCopyExtParams cpB{1, static_cast<uint32_t>(this->numChannelsPerCore * this->typeLength), 0, 0, 0};
    DataCopyPad(gradBiasGm[this->channelStart], tmpBuf, cpB);
    PipeBarrier<PIPE_MTE3>();
    inQueueInput.FreeTensor(tmpBuf);

    // Write to workspace for cross-core reduction
    if (this->coreNum > 1) {
        LocalTensor<float> wsTmp = gradOutFloatBuf.Get<float>();
        for (uint32_t c = 0; c < this->numChannelsPerCore; ++c) {
            wsTmp.SetValue(c, accumLocal.GetValue(c));
        }
        for (uint32_t c = this->numChannelsPerCore; c < alignedCPC; ++c) {
            wsTmp.SetValue(c, 0.0f);
        }
        PipeBarrier<PIPE_V>();
        DataCopyExtParams cpWs{1, static_cast<uint32_t>(this->numChannelsPerCore * sizeof(float)), 0, 0, 0};
        DataCopyPad(workspaceGmWeight[this->channelStart], wsTmp, cpWs);
        PipeBarrier<PIPE_MTE3>();

        for (uint32_t c = 0; c < this->numChannelsPerCore; ++c) {
            wsTmp.SetValue(c, accumLocal.GetValue(alignedCPC + c));
        }
        for (uint32_t c = this->numChannelsPerCore; c < alignedCPC; ++c) {
            wsTmp.SetValue(c, 0.0f);
        }
        PipeBarrier<PIPE_V>();
        DataCopyPad(workspaceGmBias[this->channelStart], wsTmp, cpWs);
        PipeBarrier<PIPE_MTE3>();
    }
}

} // namespace NsBatchNormalizationGrad
#endif // BATCH_NORMALIZATION_GRAD_H_
