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
    __aicore__ inline void ComputeLogSoftmax();
    __aicore__ inline void ComputeAlpha();
    __aicore__ inline void ComputeBeta();
    __aicore__ inline void ComputeGrad();
    __aicore__ inline float LogAdd(float a, float b);
    __aicore__ inline void ComputeLogSoftmaxForVector(const LocalTensor<float>& inputFloat, LocalTensor<float>& outputFloat);
    __aicore__ inline int64_t GetPosOffset(int32_t sampleIdx, int32_t t, int32_t u);
    __aicore__ inline GlobalTensor<float>& GetLogProbGm();
    __aicore__ inline int32_t GetTargetLabel(int32_t sample, int32_t targetIdx);
    __aicore__ inline void SyncAll();

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueLogits;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueGrad;

    GlobalTensor<float> logitsGm;
    GlobalTensor<int32_t> targetsGm;
    GlobalTensor<int32_t> logitLengthsGm;
    GlobalTensor<int32_t> targetLengthsGm;
    GlobalTensor<float> lossGm;
    GlobalTensor<float> gradGm;
    GlobalTensor<float> alphaGm;
    GlobalTensor<float> betaGm;

    int64_t blockLength_ = 0;
    int64_t tileNum_ = 0;
    uint32_t tileLength_ = 0;
    int64_t blank_ = 0;
    int32_t blankIdx_ = 0;
    float clamp_ = -1.0f;
    bool fusedLogSoftmax_ = true;
    int64_t vocabSize_ = 0;
    int64_t batchSize_ = 0;
    int64_t posStart_ = 0;
    int64_t posEnd_ = 0;
    int64_t sampleStart_ = 0;
    int64_t sampleEnd_ = 0;
    int64_t maxTargetLength_ = 0;
    
    TBuf<TPosition::VECCALC> tempBuf1;
    TBuf<TPosition::VECCALC> tempBuf2;
    TBuf<TPosition::VECCALC> tempBuf3;
};

__aicore__ inline void OptimizedTransducer::Init(GM_ADDR logits, GM_ADDR targets, GM_ADDR logitLengths,
                                                     GM_ADDR targetLengths, GM_ADDR loss, GM_ADDR grad, GM_ADDR workspace,
                                                     const OptimizedTransducerTilingData* tilingData)
{
    vocabSize_ = tilingData->vocabSize;
    int64_t totalPositions = tilingData->totalPositions;
    blockLength_ = totalPositions * vocabSize_ / AscendC::GetBlockNum();
    tileNum_ = tilingData->tileNum;
    tileLength_ = blockLength_ / tileNum_ / BUFFER_NUM;
    blank_ = tilingData->blank;
    blankIdx_ = (blank_ < 0) ? (static_cast<int32_t>(vocabSize_) - 1) : static_cast<int32_t>(blank_);
    clamp_ = tilingData->clamp;
    fusedLogSoftmax_ = tilingData->fusedLogSoftmax;
    batchSize_ = tilingData->batchSize;
    maxTargetLength_ = tilingData->maxTargetLength;

    int32_t blockIdx = AscendC::GetBlockIdx();
    int32_t blockNum = AscendC::GetBlockNum();
    int32_t ubsize = AscendC::GetUbSize();
    int64_t positionsPerBlock = totalPositions / blockNum;
    int64_t remainder = totalPositions % blockNum;
    posStart_ = blockIdx * positionsPerBlock + (blockIdx < remainder ? blockIdx : remainder);  //前 remainder 个 block 多处理 1 个位置
    posEnd_ = posStart_ + positionsPerBlock + (blockIdx < remainder ? 1 : 0);
    
    int64_t samplesPerBlock = batchSize_ / blockNum;
    int64_t sampleRemainder = batchSize_ % blockNum;
    sampleStart_ = blockIdx * samplesPerBlock + (blockIdx < sampleRemainder ? blockIdx : sampleRemainder);  // 同上
    sampleEnd_ = sampleStart_ + samplesPerBlock + (blockIdx < sampleRemainder ? 1 : 0);

    logitsGm.SetGlobalBuffer((__gm__ float*)logits + blockLength_ * AscendC::GetBlockIdx(), blockLength_);
    gradGm.SetGlobalBuffer((__gm__ float*)grad + blockLength_ * AscendC::GetBlockIdx(), blockLength_);
    lossGm.SetGlobalBuffer((__gm__ float*)loss, batchSize_);
    targetsGm.SetGlobalBuffer((__gm__ int32_t*)targets, batchSize_ * maxTargetLength_);
    logitLengthsGm.SetGlobalBuffer((__gm__ int32_t*)logitLengths, batchSize_);
    targetLengthsGm.SetGlobalBuffer((__gm__ int32_t*)targetLengths, batchSize_);
    
    void* userWorkspace = GetUserWorkspace(workspace);
    alphaGm.SetGlobalBuffer((__gm__ float*)userWorkspace, totalPositions);
    betaGm.SetGlobalBuffer((__gm__ float*)userWorkspace + totalPositions, totalPositions);
    
    tempBuf1.Init(TPosition::VECCALC, ubsize / 3);
    tempBuf2.Init(TPosition::VECCALC, ubsize / 3);
    tempBuf3.Init(TPosition::VECCALC, ubsize / 3);
}


__aicore__ inline void OptimizedTransducer::ComputeLogSoftmaxForVector(
    const LocalTensor<float>& inputFloat, LocalTensor<float>& outputFloat)
{
    // 计算公式: log_softmax(x_i) = x_i - max(x) - log(sum(exp(x_j - max(x))))
    // 数值稳定实现步骤:
    //   1. maxVal = max(x)                    // 计算最大值
    //   2. xShifted = x - maxVal              // 减去最大值
    //   3. expXShifted = exp(xShifted)        // 计算指数
    //   4. sumExp = sum(expXShifted)          // 求和
    //   5. logSum = log(sumExp)               // 计算对数
    //   6. output = x - maxVal - logSum       // 最终结果
    
    // 准备 buffer
    uint32_t bufOffset = 0;
    LocalTensor<float> xShifted = tempBuf3.GetWithOffset<float>(vocabSize_, bufOffset);
    bufOffset += vocabSize_ * sizeof(float);
    LocalTensor<float> maxReduceBuf = tempBuf3.GetWithOffset<float>(1, bufOffset);
    bufOffset += 1 * sizeof(float);
    LocalTensor<float> maxWorkBuf = tempBuf3.GetWithOffset<float>(8, bufOffset);
    bufOffset += 8 * sizeof(float);
    LocalTensor<float> sumReduceBuf = tempBuf3.GetWithOffset<float>(1, bufOffset);
    bufOffset += 1 * sizeof(float);
    LocalTensor<float> sumWorkBuf = tempBuf3.GetWithOffset<float>(8, bufOffset);
    
    // 步骤1: 计算最大值 maxVal = max(x)
    maxReduceBuf.SetValue(0, -1e10f);
    AscendC::ReduceMax(maxReduceBuf, inputFloat, maxWorkBuf, vocabSize_);
    float maxVal = maxReduceBuf.GetValue(0);
    
    // 步骤2: 减去最大值 xShifted = x - maxVal
    AscendC::Adds(xShifted, inputFloat, -maxVal, vocabSize_);
    
    // 步骤3: 计算指数 exp(xShifted)，结果覆盖 xShifted
    AscendC::Exp(xShifted, xShifted, vocabSize_);
    
    // 步骤4-5: 计算和与对数 sumExp = sum(exp(xShifted)), logSum = log(sumExp)
    sumReduceBuf.SetValue(0, 0.0f);
    AscendC::ReduceSum(sumReduceBuf, xShifted, sumWorkBuf, vocabSize_);
    float sumExp = sumReduceBuf.GetValue(0);
    float logSum = logf(sumExp);
    
    // 步骤6: 计算最终结果 output = x - maxVal - logSum
    AscendC::Adds(xShifted, inputFloat, -maxVal, vocabSize_);
    AscendC::Adds(outputFloat, xShifted, -logSum, vocabSize_);
    
    // 输出结果（确保数据类型正确）
    AscendC::Cast<float, float>(outputFloat, outputFloat, AscendC::RoundMode::CAST_NONE, vocabSize_);
}

__aicore__ inline void OptimizedTransducer::ComputeLogSoftmax()
{
    if (!fusedLogSoftmax_) {
        return;
    }
    
    LocalTensor<float>  inputFloat = tempBuf1.Get<float>(vocabSize_);
    LocalTensor<float> outputFloat = tempBuf2.Get<float>(vocabSize_);
    
    for (int64_t pos = posStart_; pos < posEnd_; ++pos) {
        AscendC::DataCopy(inputFloat, logitsGm[pos * vocabSize_], vocabSize_);
        ComputeLogSoftmaxForVector(inputFloat, outputFloat);
        AscendC::DataCopy(gradGm[pos * vocabSize_], outputFloat, vocabSize_);
    }
}


__aicore__ inline int64_t OptimizedTransducer::GetPosOffset(int32_t sampleIdx, int32_t t, int32_t u)
{
    int32_t T = logitLengthsGm.GetValue(sampleIdx);
    int32_t U = targetLengthsGm.GetValue(sampleIdx) + 1;
    
    int64_t offset = 0;
    for (int32_t s = 0; s < sampleIdx; ++s) {
        int32_t Ts = logitLengthsGm.GetValue(s);
        int32_t Us = targetLengthsGm.GetValue(s) + 1;  //logits 的 U 维度是 target_length + 1
        offset += Ts * Us;
    }
    
    offset += t * U + u;
    return offset * vocabSize_;
}

__aicore__ inline GlobalTensor<float>& OptimizedTransducer::GetLogProbGm()
{
    return fusedLogSoftmax_ ? gradGm : logitsGm;
}

__aicore__ inline int32_t OptimizedTransducer::GetTargetLabel(int32_t sample, int32_t targetIdx)
{
    return targetsGm.GetValue(sample * maxTargetLength_ + targetIdx);
}

__aicore__ inline float OptimizedTransducer::LogAdd(float a, float b)
{
    // LogAdd(a, b) = log(exp(a) + exp(b)) = max(a,b) + log(1 + exp(-|a-b|))
    float maxVal = (a > b) ? a : b;
    float diff = fabsf(a - b);
    if (diff > 10.0f) {
        return maxVal;
    }
    float expNegDiff = expf(-diff);
    float logTerm = logf(1.0f + expNegDiff);
    return maxVal + logTerm;
}

__aicore__ inline void OptimizedTransducer::SyncAll()
{
    AscendC::SyncAll<>();
}
    
__aicore__ inline void OptimizedTransducer::ComputeAlpha()
{
    GlobalTensor<float>& logProbGm = GetLogProbGm();
    
    for (int32_t sample = sampleStart_; sample < sampleEnd_; ++sample) {
        int32_t T = logitLengthsGm.GetValue(sample);
        int32_t U = targetLengthsGm.GetValue(sample) + 1;
        
        int64_t offset00 = GetPosOffset(sample, 0, 0);
        alphaGm.SetValue(offset00 / vocabSize_, 0.0f);
    
        for (int32_t u = 1; u < U; ++u) {
            int64_t offsetCur = GetPosOffset(sample, 0, u);
            int64_t offsetPrev = GetPosOffset(sample, 0, u - 1);
            int32_t label = GetTargetLabel(sample, u - 1);
            float logPLabel = logProbGm.GetValue(offsetPrev + label);
            float alphaPrev = alphaGm.GetValue(offsetPrev / vocabSize_);
            alphaGm.SetValue(offsetCur / vocabSize_, alphaPrev + logPLabel);
        }
        
        for (int32_t t = 1; t < T; ++t) {
            int64_t offsetCur = GetPosOffset(sample, t, 0);
            int64_t offsetPrev = GetPosOffset(sample, t - 1, 0);
            float logPBlank = logProbGm.GetValue(offsetPrev + blankIdx_);
            float alphaPrev = alphaGm.GetValue(offsetPrev / vocabSize_);
            alphaGm.SetValue(offsetCur / vocabSize_, alphaPrev + logPBlank);
        }
        
        for (int32_t t = 1; t < T; ++t) {
            for (int32_t u = 1; u < U; ++u) {
                int64_t offsetCur = GetPosOffset(sample, t, u);
                int64_t offsetFromT = GetPosOffset(sample, t - 1, u);
                int64_t offsetFromU = GetPosOffset(sample, t, u - 1);
                float logPBlank = logProbGm.GetValue(offsetFromT + blankIdx_);
                int32_t label = GetTargetLabel(sample, u - 1);
                float logPLabel = logProbGm.GetValue(offsetFromU + label);
                float alphaFromT = alphaGm.GetValue(offsetFromT / vocabSize_) + logPBlank;
                float alphaFromU = alphaGm.GetValue(offsetFromU / vocabSize_) + logPLabel;
                float alphaCur = LogAdd(alphaFromT, alphaFromU);
                alphaGm.SetValue(offsetCur / vocabSize_, alphaCur);
            }
        }
        
        int64_t offsetEnd = GetPosOffset(sample, T - 1, U - 1);
        float loss = -alphaGm.GetValue(offsetEnd / vocabSize_);
        lossGm.SetValue(sample, loss);
    }
}

__aicore__ inline void OptimizedTransducer::ComputeBeta()
{
    GlobalTensor<float>& logProbGm = GetLogProbGm();
    
    for (int32_t sample = sampleStart_; sample < sampleEnd_; ++sample) {
        int32_t T = logitLengthsGm.GetValue(sample);
        int32_t U = targetLengthsGm.GetValue(sample) + 1;
        
        int64_t offsetEnd = GetPosOffset(sample, T - 1, U - 1);
        betaGm.SetValue(offsetEnd / vocabSize_, 0.0f);
        
        for (int32_t u = U - 2; u >= 0; --u) {
            int64_t offsetCur = GetPosOffset(sample, T - 1, u);
            int64_t offsetNext = GetPosOffset(sample, T - 1, u + 1);
            int32_t label = GetTargetLabel(sample, u);
            float logPLabel = logProbGm.GetValue(offsetNext + label);
            float betaNext = betaGm.GetValue(offsetNext / vocabSize_);
            betaGm.SetValue(offsetCur / vocabSize_, betaNext + logPLabel);
        }
        
        for (int32_t t = T - 2; t >= 0; --t) {
            int64_t offsetCur = GetPosOffset(sample, t, U - 1);
            int64_t offsetNext = GetPosOffset(sample, t + 1, U - 1);
            float logPBlank = logProbGm.GetValue(offsetNext + blankIdx_);
            float betaNext = betaGm.GetValue(offsetNext / vocabSize_);
            betaGm.SetValue(offsetCur / vocabSize_, betaNext + logPBlank);
        }
        
        for (int32_t t = T - 2; t >= 0; --t) {
            for (int32_t u = U - 2; u >= 0; --u) {
                int64_t offsetCur = GetPosOffset(sample, t, u);
                int64_t offsetToT = GetPosOffset(sample, t + 1, u);
                int64_t offsetToU = GetPosOffset(sample, t, u + 1);
                float logPBlank = logProbGm.GetValue(offsetToT + blankIdx_);
                int32_t label = GetTargetLabel(sample, u);
                float logPLabel = logProbGm.GetValue(offsetToU + label);
                float betaToT = betaGm.GetValue(offsetToT / vocabSize_) + logPBlank;
                float betaToU = betaGm.GetValue(offsetToU / vocabSize_) + logPLabel;
                float betaCur = LogAdd(betaToT, betaToU);
                betaGm.SetValue(offsetCur / vocabSize_, betaCur);
            }
        }
    }
}

__aicore__ inline void OptimizedTransducer::ComputeGrad()
{

    
    GlobalTensor<float>& logProbGm = GetLogProbGm();
    
    LocalTensor<float> gradVec = tempBuf2.Get<float>();
    LocalTensor<float> logProbVec = tempBuf1.Get<float>();
    
    // 计算第一个position的sample, t, u
    int32_t sample = 0;
    int32_t t = 0;
    int32_t u = 0;
    int64_t accumulatedPos = 0;
    for (int32_t s = 0; s < batchSize_; ++s) {
        int32_t Ts = logitLengthsGm.GetValue(s);
        int32_t Us = targetLengthsGm.GetValue(s) + 1;
        int64_t positionsInSample = Ts * Us;
        
        if (posStart_ < accumulatedPos + positionsInSample) {
            sample = s;
            int64_t posInSample = posStart_ - accumulatedPos;
            t = static_cast<int32_t>(posInSample / Us);
            u = static_cast<int32_t>(posInSample % Us);
            break;
        }
        accumulatedPos += positionsInSample;
    }
    
    // 获取当前sample的T和U
    int32_t T = logitLengthsGm.GetValue(sample);
    int32_t U = targetLengthsGm.GetValue(sample) + 1;
    
    for (int64_t pos = posStart_; pos < posEnd_; ++pos) {
        int64_t offset = pos * vocabSize_;
        
        // 从 logProbGm 读取 log 概率
        AscendC::DataCopy(logProbVec, logProbGm[offset], vocabSize_);
        
        float alpha = alphaGm.GetValue(pos);
        float betaCur = betaGm.GetValue(pos);
        
        // 计算 beta_next
        float betaNext = 0.0f;
        if (t < T - 1 && u < U - 1) {
            int64_t offsetNextT = GetPosOffset(sample, t + 1, u);
            int64_t offsetNextU = GetPosOffset(sample, t, u + 1);
            int32_t label = GetTargetLabel(sample, u);
            float logPBlank = logProbGm.GetValue(offsetNextT + blankIdx_);
            float logPLabel = logProbGm.GetValue(offsetNextU + label);
            float betaNextT = betaGm.GetValue(offsetNextT / vocabSize_) + logPBlank;
            float betaNextU = betaGm.GetValue(offsetNextU / vocabSize_) + logPLabel;
            betaNext = LogAdd(betaNextT, betaNextU);
        } else if (t < T - 1) {
            int64_t offsetNextT = GetPosOffset(sample, t + 1, u);
            float logPBlank = logProbGm.GetValue(offsetNextT + blankIdx_);
            betaNext = betaGm.GetValue(offsetNextT / vocabSize_) + logPBlank;
        } else if (u < U - 1) {
            int64_t offsetNextU = GetPosOffset(sample, t, u + 1);
            int32_t label = GetTargetLabel(sample, u);
            float logPLabel = logProbGm.GetValue(offsetNextU + label);
            betaNext = betaGm.GetValue(offsetNextU / vocabSize_) + logPLabel;
        }
        
        float loss = lossGm.GetValue(sample);
        
        LocalTensor<float> termPosBuf = tempBuf2.Get<float>();
        LocalTensor<float> termNegBuf = tempBuf1.Get<float>();
        
        // expArgPos = logPk + (alpha + betaCur - loss)
        float constPos = alpha + betaCur - loss;
        AscendC::Adds(termPosBuf, logProbVec, constPos, vocabSize_);
        
        // expArgNeg = logPk + (alpha + betaNext - loss)
        float constNeg = alpha + betaNext - loss;
        AscendC::Adds(termNegBuf, logProbVec, constNeg, vocabSize_);
        
        AscendC::Exp(termPosBuf, termPosBuf, vocabSize_);
        AscendC::Exp(termNegBuf, termNegBuf, vocabSize_);
        AscendC::Sub(gradVec, termPosBuf, termNegBuf, vocabSize_);
        PipeBarrier<PIPE_V>();
        
        if (clamp_ > 0.0f) {
            AscendC::Maxs(gradVec, gradVec, -clamp_, vocabSize_);
            AscendC::Mins(gradVec, gradVec, clamp_, vocabSize_);
        }
        
        AscendC::DataCopy(gradGm[offset], gradVec, vocabSize_);
        
        // 更新 sample, t, u, T, U
        if (u < U - 1) {
            ++u;
        } else if (t < T - 1) {
            ++t;
            u = 0;
        } else {
            // 移动到下一个sample
            ++sample;
            if (sample < batchSize_) {
                T = logitLengthsGm.GetValue(sample);
                U = targetLengthsGm.GetValue(sample) + 1;
                t = 0;
                u = 0;
            }
        }
    }
}

__aicore__ inline void OptimizedTransducer::Process()
{
    ComputeLogSoftmax();
    SyncAll();
    ComputeAlpha();
    
    if (clamp_ == -2.0f) {
        return;
    }
    
    ComputeBeta();
    SyncAll();

    ComputeGrad();
}

} // namespace NsOptimizedTransducer
#endif // __OPTIMIZED_TRANSDUCER_H__