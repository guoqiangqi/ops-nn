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
    __aicore__ inline void ComputeLogSoftmaxForVector(const LocalTensor<float>& inputFloat, LocalTensor<float>& outputFloat);
    __aicore__ inline int64_t GetPosOffsetLocal(int32_t U, int32_t t, int32_t u);
    __aicore__ inline GlobalTensor<float>& GetLogProbGm();
    __aicore__ inline int32_t GetTargetLabel(int32_t sample, int32_t targetIdx);
    __aicore__ inline void SyncAll();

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
    uint32_t scalarBufSize_ = 32;
    int64_t batchSize_ = 0;
    
    int64_t sampleStart_ = 0;
    int64_t sampleEnd_ = 0;
    int64_t maxTargetLength_ = 0;
    
    int64_t currentSampleOffset_ = 0;
    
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
    scalarBufSize_ = blockSize_;  
    
    vocabSize_ = tilingData->vocabSize;
    uint32_t elementsPerBlock = blockSize_ / sizeof(float);
    vocabSizeAligned_ = (vocabSize_ + elementsPerBlock - 1) / elementsPerBlock * elementsPerBlock;
    
    int64_t totalPositions = tilingData->totalPositions;
    int32_t blockIdx = GetBlockIdx();
    int32_t blockNum = GetBlockNum();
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
    
    auto userWorkspace = GetUserWorkspace(workspace);
    alphaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(userWorkspace), totalPositions);
    betaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(userWorkspace) + totalPositions, totalPositions);
    
    uint64_t mainBufSize = (ubsize - scalarBufSize_) / 3;
    pipe.InitBuffer(tempBuf1, mainBufSize);
    pipe.InitBuffer(tempBuf2, mainBufSize);
    pipe.InitBuffer(tempBuf3, mainBufSize);
    pipe.InitBuffer(scalarBuf_, scalarBufSize_);
    
    scalarLocal_ = scalarBuf_.Get<float>();
    
    // 等待所有核心完成初始化
    PipeBarrier<PIPE_ALL>();
    
    currentSampleOffset_ = 0;
    for (int32_t s = 0; s < sampleStart_; ++s) {
        int32_t T = logitLengthsGm.GetValue(s);
        int32_t U = targetLengthsGm.GetValue(s) + 1;
        currentSampleOffset_ += T * U;
    }
}


__aicore__ inline void OptimizedTransducer::ComputeLogSoftmaxForVector(
    const LocalTensor<float>& inputFloat, LocalTensor<float>& outputFloat)
{
    // 计算公式: log_softmax(x_i) = x_i - max(x) - log(sum(exp(x_j - max(x))))
    
    uint32_t bufOffset = 0;
    LocalTensor<float> xShifted = tempBuf3.GetWithOffset<float>(vocabSizeAligned_, bufOffset);
    bufOffset += vocabSizeAligned_ * sizeof(float);
    
    uint32_t elementsPerBlock = blockSize_ / sizeof(float);
    LocalTensor<float> maxReduceBuf = tempBuf3.GetWithOffset<float>(elementsPerBlock, bufOffset);
    bufOffset += elementsPerBlock * sizeof(float);
    
    LocalTensor<float> maxWorkBuf = tempBuf3.GetWithOffset<float>(elementsPerBlock, bufOffset);
    bufOffset += elementsPerBlock * sizeof(float);
    
    LocalTensor<float> sumReduceBuf = tempBuf3.GetWithOffset<float>(elementsPerBlock, bufOffset);
    bufOffset += elementsPerBlock * sizeof(float);
    
    LocalTensor<float> sumWorkBuf = tempBuf3.GetWithOffset<float>(elementsPerBlock, bufOffset);
    AscendC::ReduceMax(maxReduceBuf, inputFloat, maxWorkBuf, vocabSizeAligned_);
    float maxVal = maxReduceBuf.GetValue(0);
    
    AscendC::Adds(xShifted, inputFloat, -maxVal, vocabSizeAligned_);
    
    AscendC::Exp(xShifted, xShifted, vocabSizeAligned_);
    
    AscendC::ReduceSum(sumReduceBuf, xShifted, sumWorkBuf, vocabSizeAligned_);
    float sumExp = sumReduceBuf.GetValue(0);
    float logSum = ScalarLog(sumExp);
    
    // [DEBUG] 打印 LogSoftmax 中间结果
    // if (AscendC::GetBlockIdx() == 0 && bufOffset == 0) {
    //      AscendC::printf("Block %d: maxVal=%f, sumExp=%f, logSum=%f\n", AscendC::GetBlockIdx(), maxVal, sumExp, logSum);
    // }

    AscendC::Adds(xShifted, inputFloat, -maxVal, vocabSizeAligned_);
    AscendC::Adds(outputFloat, xShifted, -logSum, vocabSizeAligned_);
}

__aicore__ inline void OptimizedTransducer::ComputeLogSoftmax(int32_t sampleIdx)
{
    if (!fusedLogSoftmax_) {
        return;
    }
    
    int32_t T = logitLengthsGm.GetValue(sampleIdx);
    int32_t U = targetLengthsGm.GetValue(sampleIdx) + 1;
    int64_t totalPos = T * U;

    LocalTensor<float> inputFloat = tempBuf1.Get<float>(vocabSizeAligned_);
    LocalTensor<float> outputFloat = tempBuf2.Get<float>(vocabSizeAligned_);
    
    AscendC::DataCopyExtParams copyOutParams{1, static_cast<uint32_t>(vocabSize_ * sizeof(float)), 0, 0, 0};
    
    for (int64_t i = 0; i < totalPos; ++i) {
        int64_t offset = (currentSampleOffset_ + i) * vocabSize_;
        AscendC::DataCopy(inputFloat, logitsGm[offset], vocabSizeAligned_);
        ComputeLogSoftmaxForVector(inputFloat, outputFloat);
        AscendC::DataCopyPad(gradGm[offset], outputFloat, copyOutParams);
    }
    
    // [DEBUG] 检查 ComputeLogSoftmax 写入是否完成
    // int64_t testOffset = (currentSampleOffset_) * vocabSize_;
    // float testVal = gradGm.GetValue(testOffset);
    // AscendC::printf("Sample %d: LogSoftmax finish. First value: %f\n", sampleIdx, testVal);

    // 确保 LogSoftmax 全部写回 GM
    AscendC::SetAtomicOp();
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
    if (diff > 10.0f) {
        return maxVal;
    }
    float expNegDiff = ScalarExp(-diff);
    float logTerm = ScalarLog(1.0f + expNegDiff);
    return maxVal + logTerm;
}

__aicore__ inline void OptimizedTransducer::SyncAll()
{
    // AscendC::SyncAll<>(); // 不需要核间同步
    PipeBarrier<PIPE_ALL>();
}
    
__aicore__ inline void OptimizedTransducer::ComputeAlpha(int32_t sampleIdx)
{
    GlobalTensor<float>& logProbGm = GetLogProbGm();
    int32_t T = logitLengthsGm.GetValue(sampleIdx);
    int32_t U = targetLengthsGm.GetValue(sampleIdx) + 1;
    
    int64_t offset00 = GetPosOffsetLocal(U, 0, 0);
    alphaGm.SetValue(offset00 / vocabSize_, 0.0f);

    // [DEBUG] 打印初始 alpha(0,0)
    // AscendC::printf("Sample %d: Init Alpha(0,0) = %f\n", sampleIdx, 0.0f);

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
    
    // [DEBUG] 打印最终 Loss 计算
    // AscendC::printf("Sample %d: T=%d, U=%d, Alpha(T-1, U-1)=%f, LogPBlankEnd=%f, Loss=%f\n", 
    //                sampleIdx, T, U, alphaEnd, logPBlankEnd, loss);

    // [Fix] 使用 DataCopy 替代 SetValue 以强制刷新 Cache，解决 Host 读取为 0 的问题
    // 注意：DataCopy 需要 32 字节对齐，这里我们复用 scalarLocal_ (大小为 blockSize >= 32)
    scalarLocal_.SetValue(0, loss);
    
    // 构造 DataCopyExtParams 进行非连续/小数据搬运
    // frameCount=1, elementCount=1*sizeof(float), srcStride=0, dstStride=0, dstOffset=0
    AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
    AscendC::DataCopyPad(lossGm[sampleIdx], scalarLocal_, copyParams);
    
    // 确保 Alpha 和 Loss 写回 GM
    // 增加一个额外的 fence 保证写入可见
    AscendC::SetAtomicOp();
    
    PipeBarrier<PIPE_ALL>();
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
    // 确保 Beta 写回 GM
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void OptimizedTransducer::ComputeGrad(int32_t sampleIdx)
{
    GlobalTensor<float>& logProbGm = GetLogProbGm();
    int32_t T = logitLengthsGm.GetValue(sampleIdx);
    int32_t U = targetLengthsGm.GetValue(sampleIdx) + 1;
    
    int64_t offset00 = GetPosOffsetLocal(U, 0, 0);
    float beta00 = betaGm.GetValue(offset00 / vocabSize_);
    float loss = -beta00;
    
    LocalTensor<float> gradVec = tempBuf2.Get<float>(vocabSizeAligned_);
    LocalTensor<float> logProbVec = tempBuf1.Get<float>(vocabSizeAligned_);
    
    AscendC::DataCopyExtParams copyOutParams{1, static_cast<uint32_t>(vocabSize_ * sizeof(float)), 0, 0, 0};
    
    bool lossInvalid = (loss > 1e30f || loss < -1e30f || loss != loss);

    for (int32_t t = 0; t < T; ++t) {
        for (int32_t u = 0; u < U; ++u) {
            int64_t offset = GetPosOffsetLocal(U, t, u);
            
            if (lossInvalid) {
                AscendC::Duplicate(gradVec, 0.0f, vocabSizeAligned_);
                AscendC::DataCopyPad(gradGm[offset], gradVec, copyOutParams);
                continue;
            }
            
            AscendC::DataCopy(logProbVec, logProbGm[offset], vocabSizeAligned_);
            float alpha = alphaGm.GetValue(offset / vocabSize_);
            float c = alpha + loss;
            
            AscendC::Duplicate(gradVec, 0.0f, vocabSizeAligned_);
            
            float logPBlank = logProbVec.GetValue(blankIdx_);
            float gBlank = logPBlank + c;
            
            if (t == T - 1 && u == U - 1) {
                float gradBlank = -ScalarExp(gBlank);
                gradVec.SetValue(blankIdx_, gradBlank);
            } else if (t < T - 1) {
                int64_t offsetNextT = GetPosOffsetLocal(U, t + 1, u);
                float betaNextT = betaGm.GetValue(offsetNextT / vocabSize_);
                float gradBlank = -ScalarExp(gBlank + betaNextT);
                gradVec.SetValue(blankIdx_, gradBlank);
            }
            
            int32_t targetLabel = (u < U - 1) ? GetTargetLabel(sampleIdx, u) : -1;
            if (targetLabel >= 0 && targetLabel < vocabSize_) {
                float logPLabel = logProbVec.GetValue(targetLabel);
                float gLabel = logPLabel + c;
                int64_t offsetNextU = GetPosOffsetLocal(U, t, u + 1);
                float betaNextU = betaGm.GetValue(offsetNextU / vocabSize_);
                float gradLabel = -ScalarExp(gLabel + betaNextU);
                gradVec.SetValue(targetLabel, gradLabel);
            }
            
            if (clamp_ > 0.0f) {
                AscendC::Maxs(gradVec, gradVec, -clamp_, vocabSizeAligned_);
                AscendC::Mins(gradVec, gradVec, clamp_, vocabSizeAligned_);
            }
            
            AscendC::DataCopyPad(gradGm[offset], gradVec, copyOutParams);
        }
    }
}

__aicore__ inline void OptimizedTransducer::Process()
{
    for (int32_t sample = sampleStart_; sample < sampleEnd_; ++sample) {
        ComputeLogSoftmax(sample);
        SyncAll();
        
        ComputeAlpha(sample);
        SyncAll();
        
        if (clamp_ != -2.0f) {
            ComputeBeta(sample);
            SyncAll();
            
            ComputeGrad(sample);
            SyncAll();
        }
        
        int32_t T = logitLengthsGm.GetValue(sample);
        int32_t U = targetLengthsGm.GetValue(sample) + 1;
        currentSampleOffset_ += T * U;
    }
}

} // namespace NsOptimizedTransducer
#endif // __OPTIMIZED_TRANSDUCER_H__