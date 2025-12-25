/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file optimized_transducer.h
 * \brief
 */
#ifndef __OPTIMIZED_TRANSDUCER_H__
#define __OPTIMIZED_TRANSDUCER_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "optimized_transducer_tiling_data.h"
#include "optimized_transducer_tiling_key.h"

namespace NsOptimizedTransducer {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

class OptimizedTransducer {
public:
    __aicore__ inline OptimizedTransducer(){};

    __aicore__ inline void Init(GM_ADDR logits, GM_ADDR targets, GM_ADDR logitLengths, GM_ADDR targetLengths,
                                GM_ADDR loss, GM_ADDR grad, GM_ADDR workspace, const OptimizedTransducerTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline float ScalarLog(float x);
    __aicore__ inline float ScalarExp(float x);
    __aicore__ inline float ScalarAbs(float x);
    __aicore__ inline void ComputeLogSoftmax(int32_t sampleIdx);
    __aicore__ inline void ComputeAlpha(int32_t sampleIdx);
    __aicore__ inline void ComputeBeta(int32_t sampleIdx);
    __aicore__ inline void ComputeGrad(int32_t sampleIdx);
    __aicore__ inline float LogAdd(float a, float b);
    __aicore__ inline void ComputeLogSoftmaxForVector(int64_t gmOffset, int32_t length);
    __aicore__ inline void ComputeLogSoftmaxFastPath(int64_t gmOffset, int32_t length, uint32_t lengthAligned);
    __aicore__ inline void ComputeLogSoftmaxTilingPath(int64_t gmOffset, int32_t length, uint32_t tileLen);

    __aicore__ inline void ComputeGradForVector(int64_t gmOffset, int32_t length, float logGamma, float c, 
                                                float gradBlankPosterior, float gradLabelPosterior, 
                                                int32_t targetLabel);
    __aicore__ inline void ComputeGradFastPath(int64_t gmOffset, int32_t length, uint32_t lengthAligned, 
                                               float logGamma, float c, float gradBlankPosterior, 
                                               float gradLabelPosterior, int32_t targetLabel);
    __aicore__ inline void ComputeGradTilingPath(int64_t gmOffset, int32_t length, uint32_t tileLen, 
                                                 float logGamma, float c, float gradBlankPosterior, 
                                                 float gradLabelPosterior, int32_t targetLabel);

    __aicore__ inline int64_t GetPosOffsetLocal(int32_t U, int32_t t, int32_t u);
    __aicore__ inline GlobalTensor<float>& GetLogProbGm();
    __aicore__ inline int32_t GetTargetLabel(int32_t sample, int32_t targetIdx);

private:
    GlobalTensor<float> logitsGm;
    GlobalTensor<int32_t> targetsGm;
    GlobalTensor<int32_t> logitLengthsGm;
    GlobalTensor<int32_t> targetLengthsGm;
    GlobalTensor<float> lossGm;
    GlobalTensor<float> gradGm;
    GlobalTensor<float> alphaGm;
    GlobalTensor<float> betaGm;

    int32_t blankIdx_ = 0;
    float clamp_ = -1.0f;
    bool fusedLogSoftmax_ = true;
    int64_t vocabSize_ = 0;
    int64_t vocabSizeAligned_ = 0;
    uint32_t blockSize_ = 32;
    int64_t batchSize_ = 0;
    
    int64_t sampleStart_ = 0;
    int64_t sampleEnd_ = 0;
    int64_t maxTargetLength_ = 0;
    
    int64_t currentSampleOffset_ = 0;
    uint32_t mainBufSize_ = 0;
    
    TPipe pipe;
    TBuf<TPosition::VECCALC> tempBuf1;
    TBuf<TPosition::VECCALC> tempBuf2;
    TBuf<TPosition::VECCALC> tempBuf3;
    TBuf<TPosition::VECCALC> scalarBuf_;
    LocalTensor<float> scalarLocal_;

};

__aicore__ inline void OptimizedTransducer::Init(GM_ADDR logits, GM_ADDR targets, GM_ADDR logitLengths,
                                                     GM_ADDR targetLengths, GM_ADDR loss, GM_ADDR grad, GM_ADDR workspace,
                                                     const OptimizedTransducerTilingData* tilingData)
{
    blockSize_ = tilingData->blockSize;
    
    vocabSize_ = tilingData->vocabSize;
    uint32_t elementsPerBlock = blockSize_ / sizeof(float);
    vocabSizeAligned_ = (vocabSize_ + elementsPerBlock - 1) / elementsPerBlock * elementsPerBlock;
    
    int64_t totalPositions = tilingData->totalPositions;
    int32_t blockIdx = GetBlockIdx();
    int32_t blockNum = tilingData->usedCoreNum;
    uint64_t ubsize = tilingData->ubSize;
    int64_t blank = tilingData->blank;
    
    blankIdx_ = (blank < 0) ? (static_cast<int32_t>(vocabSize_) - 1) : static_cast<int32_t>(blank);
    clamp_ = tilingData->clamp;
    fusedLogSoftmax_ = tilingData->fusedLogSoftmax;
    batchSize_ = tilingData->batchSize;
    maxTargetLength_ = tilingData->maxTargetLength;
    
    int64_t samplesPerBlock = batchSize_ / blockNum;
    int64_t sampleRemainder = batchSize_ % blockNum;
    sampleStart_ = blockIdx * samplesPerBlock + (blockIdx < sampleRemainder ? blockIdx : sampleRemainder);
    sampleEnd_ = sampleStart_ + samplesPerBlock + (blockIdx < sampleRemainder ? 1 : 0);

    int64_t totalElements = totalPositions * vocabSize_;
    logitsGm.SetGlobalBuffer((__gm__ float*)logits, totalElements);
    gradGm.SetGlobalBuffer((__gm__ float*)grad, totalElements);
    lossGm.SetGlobalBuffer((__gm__ float*)loss, batchSize_);
    targetsGm.SetGlobalBuffer((__gm__ int32_t*)targets, batchSize_ * maxTargetLength_);
    logitLengthsGm.SetGlobalBuffer((__gm__ int32_t*)logitLengths, batchSize_);
    targetLengthsGm.SetGlobalBuffer((__gm__ int32_t*)targetLengths, batchSize_);
    
    alphaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace), totalPositions);
    betaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace) + totalPositions, totalPositions);
    
    uint64_t scalarSizeAligned = 128; // Ensure enough space for vector ops and alignment
    uint64_t mainBufSizeTmp = (ubsize - scalarSizeAligned) / 3;
    mainBufSize_ = (mainBufSizeTmp / 32) * 32; // Align to 32 bytes

    pipe.InitBuffer(tempBuf1, mainBufSize_);
    pipe.InitBuffer(tempBuf2, mainBufSize_);
    pipe.InitBuffer(tempBuf3, mainBufSize_);
    pipe.InitBuffer(scalarBuf_, scalarSizeAligned);
    
    scalarLocal_ = scalarBuf_.Get<float>();
    
    currentSampleOffset_ = 0;
    for (int32_t s = 0; s < sampleStart_; ++s) {
        int32_t T = logitLengthsGm.GetValue(s);
        int32_t U = targetLengthsGm.GetValue(s) + 1;
        currentSampleOffset_ += T * U;
    }
}

__aicore__ inline void OptimizedTransducer::ComputeLogSoftmaxForVector(int64_t gmOffset, int32_t length)
{
    uint32_t tileLen = (mainBufSize_ / sizeof(float) - 128) / 8 * 8; 
    uint32_t lengthAligned = (length + 7) / 8 * 8;
    uint32_t loopCount = (length + tileLen - 1) / tileLen;
    LocalTensor<float> tileInput = tempBuf1.Get<float>(tileLen);
    LocalTensor<float> tileWork = tempBuf2.Get<float>(tileLen);
    
    LocalTensor<float> tileReduce = tempBuf3.Get<float>(8);
    LocalTensor<float> tileReduceWork = tileReduce[8];

    float globalMax = -1.0e20f;
    float globalSum = 0.0f;

    for (uint32_t i = 0; i < loopCount; ++i) {
        int32_t curOffset = i * tileLen;
        int32_t curLen = (i == loopCount - 1) ? (length - curOffset) : tileLen;
        int32_t curLenAligned = (curLen + 7) / 8 * 8;
        
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(curLen * sizeof(float)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<float> padParams{true, 0, 0, -1.0e20f};
        
        AscendC::DataCopyPad(tileInput, logitsGm[gmOffset + curOffset], copyParams, padParams);
        PipeBarrier<PIPE_ALL>();

        AscendC::ReduceMax(tileReduce, tileInput, tileReduceWork, curLenAligned);
        float localMax = tileReduce.GetValue(0);

        AscendC::Adds(tileWork, tileInput, -localMax, curLenAligned);
        AscendC::Exp(tileWork, tileWork, curLenAligned);
        AscendC::ReduceSum(tileReduce, tileWork, tileReduceWork, curLenAligned);
        float localSum = tileReduce.GetValue(0);

        if (localMax > globalMax) {
            float correction = ScalarExp(globalMax - localMax);
            globalSum = globalSum * correction + localSum;
            globalMax = localMax;
        } else {
            float correction = ScalarExp(localMax - globalMax);
            globalSum = globalSum + localSum * correction;
        }
        PipeBarrier<PIPE_ALL>();
    }

    float finalBias = -globalMax - ScalarLog(globalSum);
    for (uint32_t i = 0; i < loopCount; ++i) {
        int32_t curOffset = i * tileLen;
        int32_t curLen = (i == loopCount - 1) ? (length - curOffset) : tileLen;
        int32_t curLenAligned = (curLen + 7) / 8 * 8;
        
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(curLen * sizeof(float)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<float> padParams{true, 0, 0, -1.0e20f};
        
        AscendC::DataCopyPad(tileInput, logitsGm[gmOffset + curOffset], copyParams, padParams);
        PipeBarrier<PIPE_ALL>();

        AscendC::Adds(tileWork, tileInput, finalBias, curLenAligned);
        AscendC::DataCopyPad(gradGm[gmOffset + curOffset], tileWork, copyParams);
        PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void OptimizedTransducer::ComputeLogSoftmax(int32_t sampleIdx)
{
    if (!fusedLogSoftmax_) {
        return;
    }
    
    int32_t T = logitLengthsGm.GetValue(sampleIdx);
    int32_t U = targetLengthsGm.GetValue(sampleIdx) + 1;
    int64_t totalPos = static_cast<int64_t>(T) * U;

    for (int64_t i = 0; i < totalPos; ++i) {
        int64_t offset = (currentSampleOffset_ + i) * vocabSize_;
        ComputeLogSoftmaxForVector(offset, static_cast<int32_t>(vocabSize_));
    }

    PipeBarrier<PIPE_ALL>();
}


__aicore__ inline int64_t OptimizedTransducer::GetPosOffsetLocal(int32_t U, int32_t t, int32_t u)
{
    return (currentSampleOffset_ + t * U + u) * vocabSize_;
}

__aicore__ inline GlobalTensor<float>& OptimizedTransducer::GetLogProbGm()
{
    return fusedLogSoftmax_ ? gradGm : logitsGm;
}

__aicore__ inline int32_t OptimizedTransducer::GetTargetLabel(int32_t sample, int32_t targetIdx)
{
    return targetsGm.GetValue(sample * maxTargetLength_ + targetIdx);
}


__aicore__ inline float OptimizedTransducer::ScalarAbs(float x)
{
    return (x >= 0.0f) ? x : -x;
}

__aicore__ inline float OptimizedTransducer::ScalarLog(float x)
{
    scalarLocal_.SetValue(0, x);
    AscendC::Ln(scalarLocal_, scalarLocal_, 1);
    return scalarLocal_.GetValue(0);
}

__aicore__ inline float OptimizedTransducer::ScalarExp(float x)
{
    scalarLocal_.SetValue(0, x);
    AscendC::Exp(scalarLocal_, scalarLocal_, 1);
    return scalarLocal_.GetValue(0);
}

__aicore__ inline float OptimizedTransducer::LogAdd(float a, float b)
{
    // LogAdd(a, b) = log(exp(a) + exp(b)) = max(a,b) + log(1 + exp(-|a-b|))
    float maxVal = (a > b) ? a : b;
    float diff = ScalarAbs(a - b);
    if (diff > 50.0f) {
        return maxVal;
    }

    float expNegDiff = ScalarExp(-diff);

    if (diff > 8.0f) {
        return maxVal + expNegDiff;
    }

    float logTerm = ScalarLog(1.0f + expNegDiff);
    
    return maxVal + logTerm;
}

    
__aicore__ inline void OptimizedTransducer::ComputeAlpha(int32_t sampleIdx)
{
    GlobalTensor<float>& logProbGm = GetLogProbGm();
    int32_t T = logitLengthsGm.GetValue(sampleIdx);
    int32_t U = targetLengthsGm.GetValue(sampleIdx) + 1;
    
    int64_t offset00 = GetPosOffsetLocal(U, 0, 0);
    alphaGm.SetValue(offset00 / vocabSize_, 0.0f);

    for (int32_t u = 1; u < U; ++u) {
        int64_t offsetCur = GetPosOffsetLocal(U, 0, u);
        int64_t offsetPrev = GetPosOffsetLocal(U, 0, u - 1);
        int32_t label = GetTargetLabel(sampleIdx, u - 1);
        float logPLabel = logProbGm.GetValue(offsetPrev + label);
        float alphaPrev = alphaGm.GetValue(offsetPrev / vocabSize_);
        alphaGm.SetValue(offsetCur / vocabSize_, alphaPrev + logPLabel);
    }
    
    for (int32_t t = 1; t < T; ++t) {
        int64_t offsetCur = GetPosOffsetLocal(U, t, 0);
        int64_t offsetPrev = GetPosOffsetLocal(U, t - 1, 0);
        float logPBlank = logProbGm.GetValue(offsetPrev + blankIdx_);
        float alphaPrev = alphaGm.GetValue(offsetPrev / vocabSize_);
        alphaGm.SetValue(offsetCur / vocabSize_, alphaPrev + logPBlank);
    }
    
    for (int32_t t = 1; t < T; ++t) {
        for (int32_t u = 1; u < U; ++u) {
            int64_t offsetCur = GetPosOffsetLocal(U, t, u);
            int64_t offsetFromT = GetPosOffsetLocal(U, t - 1, u);
            int64_t offsetFromU = GetPosOffsetLocal(U, t, u - 1);
            float logPBlank = logProbGm.GetValue(offsetFromT + blankIdx_);
            int32_t label = GetTargetLabel(sampleIdx, u - 1);
            float logPLabel = logProbGm.GetValue(offsetFromU + label);
            float alphaFromT = alphaGm.GetValue(offsetFromT / vocabSize_) + logPBlank;
            float alphaFromU = alphaGm.GetValue(offsetFromU / vocabSize_) + logPLabel;
            float alphaCur = LogAdd(alphaFromT, alphaFromU);
            alphaGm.SetValue(offsetCur / vocabSize_, alphaCur);
        }
    }
    
    int64_t offsetEnd = GetPosOffsetLocal(U, T - 1, U - 1);
    float logPBlankEnd = logProbGm.GetValue(offsetEnd + blankIdx_);
    float alphaEnd = alphaGm.GetValue(offsetEnd / vocabSize_);
    float loss = -(alphaEnd + logPBlankEnd);

    // lossGm.SetValue(sampleIdx, loss);
    scalarLocal_.SetValue(0, loss);
    AscendC::DataCopyExtParams lossCopyParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
    AscendC::DataCopyPad(lossGm[sampleIdx], scalarLocal_, lossCopyParams);
}

__aicore__ inline void OptimizedTransducer::ComputeBeta(int32_t sampleIdx)
{
    GlobalTensor<float>& logProbGm = GetLogProbGm();
    int32_t T = logitLengthsGm.GetValue(sampleIdx);
    int32_t U = targetLengthsGm.GetValue(sampleIdx) + 1;
    
    int64_t offsetEnd = GetPosOffsetLocal(U, T - 1, U - 1);
    float logPBlankEnd = logProbGm.GetValue(offsetEnd + blankIdx_);
    betaGm.SetValue(offsetEnd / vocabSize_, logPBlankEnd);
    
    for (int32_t u = U - 2; u >= 0; --u) {
        int64_t offsetCur = GetPosOffsetLocal(U, T - 1, u);
        int64_t offsetNext = GetPosOffsetLocal(U, T - 1, u + 1);
        int32_t label = GetTargetLabel(sampleIdx, u);
        float logPLabel = logProbGm.GetValue(offsetCur + label);
        float betaNext = betaGm.GetValue(offsetNext / vocabSize_);
        betaGm.SetValue(offsetCur / vocabSize_, betaNext + logPLabel);
    }
    
    for (int32_t t = T - 2; t >= 0; --t) {
        int64_t offsetCur = GetPosOffsetLocal(U, t, U - 1);
        int64_t offsetNext = GetPosOffsetLocal(U, t + 1, U - 1);
        float logPBlank = logProbGm.GetValue(offsetCur + blankIdx_);
        float betaNext = betaGm.GetValue(offsetNext / vocabSize_);
        betaGm.SetValue(offsetCur / vocabSize_, betaNext + logPBlank);
    }
    
    for (int32_t t = T - 2; t >= 0; --t) {
        for (int32_t u = U - 2; u >= 0; --u) {
            int64_t offsetCur = GetPosOffsetLocal(U, t, u);
            int64_t offsetToT = GetPosOffsetLocal(U, t + 1, u);
            int64_t offsetToU = GetPosOffsetLocal(U, t, u + 1);
            float logPBlank = logProbGm.GetValue(offsetCur + blankIdx_);
            int32_t label = GetTargetLabel(sampleIdx, u);
            float logPLabel = logProbGm.GetValue(offsetCur + label);
            float betaToT = betaGm.GetValue(offsetToT / vocabSize_) + logPBlank;
            float betaToU = betaGm.GetValue(offsetToU / vocabSize_) + logPLabel;
            float betaCur = LogAdd(betaToT, betaToU);
            betaGm.SetValue(offsetCur / vocabSize_, betaCur);
        }
    }    
}

__aicore__ inline void OptimizedTransducer::ComputeGradForVector(int64_t gmOffset, int32_t length, float logGamma, float c,
                                                                 float gradBlankPosterior, float gradLabelPosterior, 
                                                                 int32_t targetLabel)
{
    uint32_t tileLen = (mainBufSize_ / sizeof(float) - 128) / 8 * 8; 
    uint32_t lengthAligned = (length + 7) / 8 * 8;
    uint32_t loopCount = (length + tileLen - 1) / tileLen;
    LocalTensor<float> gradVec = tempBuf2.Get<float>(tileLen);
    LocalTensor<float> logProbVec = tempBuf1.Get<float>(tileLen);

    for (uint32_t i = 0; i < loopCount; ++i) {
        int32_t curOffset = i * tileLen;
        int32_t curLen = (i == loopCount - 1) ? (length - curOffset) : tileLen;
        int32_t curLenAligned = (curLen + 7) / 8 * 8;
        
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(curLen * sizeof(float)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<float> padParams{true, 0, 0, -1.0e20f};
        
        AscendC::DataCopyPad(logProbVec, GetLogProbGm()[gmOffset + curOffset], copyParams, padParams);
        PipeBarrier<PIPE_ALL>();
        
        // grad = exp(log_softmax + logGamma)
        AscendC::Adds(gradVec, logProbVec, logGamma, curLenAligned);
        AscendC::Exp(gradVec, gradVec, curLenAligned);

        // Window Check for Blank
        int32_t startIdx = curOffset;
        int32_t endIdx = curOffset + curLen;
        
        if (blankIdx_ >= startIdx && blankIdx_ < endIdx) {
            int32_t localIdx = blankIdx_ - startIdx;
            float currentGradBlank = gradVec.GetValue(localIdx);
            gradVec.SetValue(localIdx, currentGradBlank - gradBlankPosterior);
        }
        
        // Window Check for Label
        if (targetLabel >= 0 && targetLabel >= startIdx && targetLabel < endIdx) {
            int32_t localIdx = targetLabel - startIdx;
            float currentGradLabel = gradVec.GetValue(localIdx);
            gradVec.SetValue(localIdx, currentGradLabel - gradLabelPosterior);
        }

        if (clamp_ > 0.0f) {
            AscendC::Maxs(gradVec, gradVec, -clamp_, curLenAligned);
            AscendC::Mins(gradVec, gradVec, clamp_, curLenAligned);
        }

        AscendC::DataCopyPad(gradGm[gmOffset + curOffset], gradVec, copyParams);
        PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void OptimizedTransducer::ComputeGrad(int32_t sampleIdx)
{
    GlobalTensor<float>& logProbGm = GetLogProbGm();
    int32_t T = logitLengthsGm.GetValue(sampleIdx);
    int32_t U = targetLengthsGm.GetValue(sampleIdx) + 1;
    
    int64_t offset00 = GetPosOffsetLocal(U, 0, 0);
    float beta00 = betaGm.GetValue(offset00 / vocabSize_);
    float loss = -beta00;
    
    // Check loss validity
    bool lossInvalid = (loss > 1.0e20f || loss < -1.0e20f || (loss != loss)); 

    for (int32_t t = 0; t < T; ++t) {
        for (int32_t u = 0; u < U; ++u) {
            int64_t offset = GetPosOffsetLocal(U, t, u);
            
            if (lossInvalid) {
                 ComputeGradForVector(offset, static_cast<int32_t>(vocabSize_), -1.0e20f, 0.0f, 0.0f, 0.0f, -1);
                 continue;
            }
            
            float alpha = alphaGm.GetValue(offset / vocabSize_);
            float beta = betaGm.GetValue(offset / vocabSize_);
            float c = alpha + loss;
            float logGamma = c + beta;
            
            float logPBlank = logProbGm.GetValue(offset + blankIdx_);
            float gBlank = logPBlank + c;
            
            float gradBlankPosterior = 0.0f;
            if (t == T - 1 && u == U - 1) {
                gradBlankPosterior = ScalarExp(gBlank);
            } else if (t < T - 1) {
                int64_t offsetNextT = GetPosOffsetLocal(U, t + 1, u);
                float betaNextT = betaGm.GetValue(offsetNextT / vocabSize_);
                gradBlankPosterior = ScalarExp(gBlank + betaNextT);
            }
            
            int32_t targetLabel = (u < U - 1) ? GetTargetLabel(sampleIdx, u) : -1;
            float gradLabelPosterior = 0.0f;
            if (targetLabel >= 0 && targetLabel < vocabSize_) {
                float logPLabel = logProbGm.GetValue(offset + targetLabel);
                float gLabel = logPLabel + c;
                int64_t offsetNextU = GetPosOffsetLocal(U, t, u + 1);
                float betaNextU = betaGm.GetValue(offsetNextU / vocabSize_);
                gradLabelPosterior = ScalarExp(gLabel + betaNextU);
            }
            
            ComputeGradForVector(offset, static_cast<int32_t>(vocabSize_), logGamma, c, 
                                 gradBlankPosterior, gradLabelPosterior, targetLabel);
        }
    }
}

__aicore__ inline void OptimizedTransducer::Process()
{
    for (int32_t sample = sampleStart_; sample < sampleEnd_; ++sample) {
        ComputeLogSoftmax(sample);
        
        ComputeAlpha(sample);
        
        if (clamp_ != -2.0f) {
            ComputeBeta(sample);
            ComputeGrad(sample);
        }
        
        int32_t T = logitLengthsGm.GetValue(sample);
        int32_t U = targetLengthsGm.GetValue(sample) + 1;
        currentSampleOffset_ += T * U;
    }
}

} // namespace NsOptimizedTransducer
#endif // __OPTIMIZED_TRANSDUCER_H__