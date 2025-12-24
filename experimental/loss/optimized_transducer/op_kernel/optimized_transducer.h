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
constexpr uint32_t SCALAR_BUF_SIZE = 32;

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
    int64_t batchSize_ = 0;
    int64_t posStart_ = 0;
    int64_t posEnd_ = 0;
    int64_t sampleStart_ = 0;
    int64_t sampleEnd_ = 0;
    int64_t maxTargetLength_ = 0;
    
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
    vocabSize_ = tilingData->vocabSize;
    vocabSizeAligned_ = (vocabSize_ + 8 - 1) / 8 * 8;  // 32字节对齐（8个float）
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
    
    int64_t positionsPerBlock = totalPositions / blockNum;
    int64_t remainder = totalPositions % blockNum;
    posStart_ = blockIdx * positionsPerBlock + (blockIdx < remainder ? blockIdx : remainder);  //前 remainder 个 block 多处理 1 个位置
    posEnd_ = posStart_ + positionsPerBlock + (blockIdx < remainder ? 1 : 0);
    
    int64_t samplesPerBlock = batchSize_ / blockNum;
    int64_t sampleRemainder = batchSize_ % blockNum;
    sampleStart_ = blockIdx * samplesPerBlock + (blockIdx < sampleRemainder ? blockIdx : sampleRemainder);  // 同上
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
    
    uint64_t mainBufSize = (ubsize - SCALAR_BUF_SIZE) / 3;
    pipe.InitBuffer(tempBuf1, mainBufSize);
    pipe.InitBuffer(tempBuf2, mainBufSize);
    pipe.InitBuffer(tempBuf3, mainBufSize);
    pipe.InitBuffer(scalarBuf_, SCALAR_BUF_SIZE);
    
    // 初始化标量运算的 LocalTensor
    scalarLocal_ = scalarBuf_.Get<float>();
}


__aicore__ inline void OptimizedTransducer::ComputeLogSoftmaxForVector(
    const LocalTensor<float>& inputFloat, LocalTensor<float>& outputFloat)
{
    // 计算公式: log_softmax(x_i) = x_i - max(x) - log(sum(exp(x_j - max(x))))
    
    uint32_t bufOffset = 0;
    LocalTensor<float> xShifted = tempBuf3.GetWithOffset<float>(vocabSizeAligned_, bufOffset);
    bufOffset += vocabSizeAligned_ * sizeof(float);
    
    LocalTensor<float> maxReduceBuf = tempBuf3.GetWithOffset<float>(8, bufOffset);
    bufOffset += 8 * sizeof(float);
    
    LocalTensor<float> maxWorkBuf = tempBuf3.GetWithOffset<float>(8, bufOffset);
    bufOffset += 8 * sizeof(float);
    
    LocalTensor<float> sumReduceBuf = tempBuf3.GetWithOffset<float>(8, bufOffset);
    bufOffset += 8 * sizeof(float);
    
    LocalTensor<float> sumWorkBuf = tempBuf3.GetWithOffset<float>(8, bufOffset);
    AscendC::ReduceMax(maxReduceBuf, inputFloat, maxWorkBuf, vocabSizeAligned_);
    float maxVal = maxReduceBuf.GetValue(0);
    
    AscendC::Adds(xShifted, inputFloat, -maxVal, vocabSizeAligned_);
    
    AscendC::Exp(xShifted, xShifted, vocabSizeAligned_);
    
    AscendC::ReduceSum(sumReduceBuf, xShifted, sumWorkBuf, vocabSizeAligned_);
    float sumExp = sumReduceBuf.GetValue(0);
    float logSum = ScalarLog(sumExp);
    
    AscendC::Adds(xShifted, inputFloat, -maxVal, vocabSizeAligned_);
    AscendC::Adds(outputFloat, xShifted, -logSum, vocabSizeAligned_);
}

__aicore__ inline void OptimizedTransducer::ComputeLogSoftmax()
{
    if (!fusedLogSoftmax_) {
        return;
    }
    
    LocalTensor<float> inputFloat = tempBuf1.Get<float>(vocabSizeAligned_);
    LocalTensor<float> outputFloat = tempBuf2.Get<float>(vocabSizeAligned_);
    
    AscendC::DataCopyExtParams copyOutParams{1, static_cast<uint32_t>(vocabSize_ * sizeof(float)), 0, 0, 0};
    
    for (int64_t pos = posStart_; pos < posEnd_; ++pos) {
        AscendC::DataCopy(inputFloat, logitsGm[pos * vocabSize_], vocabSizeAligned_);
        ComputeLogSoftmaxForVector(inputFloat, outputFloat);
        AscendC::DataCopyPad(gradGm[pos * vocabSize_], outputFloat, copyOutParams);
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
    AscendC::SyncAll<>();
    PipeBarrier<PIPE_ALL>();
}
    
__aicore__ inline void OptimizedTransducer::ComputeAlpha()
{
    GlobalTensor<float>& logProbGm = GetLogProbGm();
    
    for (int32_t sample = sampleStart_; sample < sampleEnd_; ++sample) {
        int32_t T = logitLengthsGm.GetValue(sample);
        int32_t U = targetLengthsGm.GetValue(sample) + 1;
        
        int64_t offset00 = GetPosOffset(sample, 0, 0);
        alphaGm.SetValue(offset00 / vocabSize_, 0.0f);
    
        // 边界: alpha(0, u) = alpha(0, u-1) + log_prob(0, u-1).symbol
        for (int32_t u = 1; u < U; ++u) {
            int64_t offsetCur = GetPosOffset(sample, 0, u);
            int64_t offsetPrev = GetPosOffset(sample, 0, u - 1);
            int32_t label = GetTargetLabel(sample, u - 1);
            float logPLabel = logProbGm.GetValue(offsetPrev + label);
            float alphaPrev = alphaGm.GetValue(offsetPrev / vocabSize_);
            alphaGm.SetValue(offsetCur / vocabSize_, alphaPrev + logPLabel);
        }
        
        // 边界: alpha(t, 0) = alpha(t-1, 0) + log_prob(t-1, 0).blank
        for (int32_t t = 1; t < T; ++t) {
            int64_t offsetCur = GetPosOffset(sample, t, 0);
            int64_t offsetPrev = GetPosOffset(sample, t - 1, 0);
            float logPBlank = logProbGm.GetValue(offsetPrev + blankIdx_);
            float alphaPrev = alphaGm.GetValue(offsetPrev / vocabSize_);
            alphaGm.SetValue(offsetCur / vocabSize_, alphaPrev + logPBlank);
        }
        
        // 一般情况: alpha(t, u) = LogAdd(alpha(t-1, u) + log_prob(t-1, u).blank,
        //                                alpha(t, u-1) + log_prob(t, u-1).symbol)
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
        
        // 修复: loss = -(alpha(T-1, U-1) + log_prob(T-1, U-1).blank)
        // 需要加上最后一个 blank 转移的概率
        int64_t offsetEnd = GetPosOffset(sample, T - 1, U - 1);
        float logPBlankEnd = logProbGm.GetValue(offsetEnd + blankIdx_);
        float loss = -(alphaGm.GetValue(offsetEnd / vocabSize_) + logPBlankEnd);
        lossGm.SetValue(sample, loss);
    }
}

__aicore__ inline void OptimizedTransducer::ComputeBeta()
{
    GlobalTensor<float>& logProbGm = GetLogProbGm();
    
    for (int32_t sample = sampleStart_; sample < sampleEnd_; ++sample) {
        int32_t T = logitLengthsGm.GetValue(sample);
        int32_t U = targetLengthsGm.GetValue(sample) + 1;
        
        // 修复: beta(T-1, U-1) = log_prob(T-1, U-1).blank (不是 0！)
        int64_t offsetEnd = GetPosOffset(sample, T - 1, U - 1);
        float logPBlankEnd = logProbGm.GetValue(offsetEnd + blankIdx_);
        betaGm.SetValue(offsetEnd / vocabSize_, logPBlankEnd);
        
        // 边界: beta(T-1, u) = beta(T-1, u+1) + log_prob(T-1, u).symbol
        // 修复: 使用当前位置 offsetCur 的概率，不是 offsetNext
        for (int32_t u = U - 2; u >= 0; --u) {
            int64_t offsetCur = GetPosOffset(sample, T - 1, u);
            int64_t offsetNext = GetPosOffset(sample, T - 1, u + 1);
            int32_t label = GetTargetLabel(sample, u);
            float logPLabel = logProbGm.GetValue(offsetCur + label);  // 修复: 使用 offsetCur
            float betaNext = betaGm.GetValue(offsetNext / vocabSize_);
            betaGm.SetValue(offsetCur / vocabSize_, betaNext + logPLabel);
        }
        
        // 边界: beta(t, U-1) = beta(t+1, U-1) + log_prob(t, U-1).blank
        // 修复: 使用当前位置 offsetCur 的概率，不是 offsetNext
        for (int32_t t = T - 2; t >= 0; --t) {
            int64_t offsetCur = GetPosOffset(sample, t, U - 1);
            int64_t offsetNext = GetPosOffset(sample, t + 1, U - 1);
            float logPBlank = logProbGm.GetValue(offsetCur + blankIdx_);  // 修复: 使用 offsetCur
            float betaNext = betaGm.GetValue(offsetNext / vocabSize_);
            betaGm.SetValue(offsetCur / vocabSize_, betaNext + logPBlank);
        }
        
        // 一般情况: beta(t, u) = LogAdd(beta(t+1, u) + log_prob(t, u).blank,
        //                               beta(t, u+1) + log_prob(t, u).symbol)
        // 修复: 使用当前位置 offsetCur 的概率
        for (int32_t t = T - 2; t >= 0; --t) {
            for (int32_t u = U - 2; u >= 0; --u) {
                int64_t offsetCur = GetPosOffset(sample, t, u);
                int64_t offsetToT = GetPosOffset(sample, t + 1, u);
                int64_t offsetToU = GetPosOffset(sample, t, u + 1);
                float logPBlank = logProbGm.GetValue(offsetCur + blankIdx_);  // 修复: 使用 offsetCur
                int32_t label = GetTargetLabel(sample, u);
                float logPLabel = logProbGm.GetValue(offsetCur + label);  // 修复: 使用 offsetCur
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
    
    LocalTensor<float> gradVec = tempBuf2.Get<float>(vocabSizeAligned_);
    LocalTensor<float> logProbVec = tempBuf1.Get<float>(vocabSizeAligned_);
    
    AscendC::DataCopyExtParams copyOutParams{1, static_cast<uint32_t>(vocabSize_ * sizeof(float)), 0, 0, 0};
    
    // 计算第一个 position 的 sample, t, u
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
    
    // 获取当前 sample 的 T 和 U
    int32_t T = logitLengthsGm.GetValue(sample);
    int32_t U = targetLengthsGm.GetValue(sample) + 1;
    
    // 获取当前 sample 的 beta(0, 0) 用于计算 loss
    int64_t offset00 = GetPosOffset(sample, 0, 0);
    float beta00 = betaGm.GetValue(offset00 / vocabSize_);
    
    for (int64_t pos = posStart_; pos < posEnd_; ++pos) {
        int64_t offset = pos * vocabSize_;
        
        // 读取 log_prob
        AscendC::DataCopy(logProbVec, logProbGm[offset], vocabSizeAligned_);
        
        float alpha = alphaGm.GetValue(pos);
        
        // CUDA 版本的 loss = -beta(0, 0)，而不是 lossGm 中存储的值
        float loss = -beta00;
        
        // 如果 loss 是 inf 或 nan，则梯度全为 0
        if (loss > 1e30f || loss < -1e30f || loss != loss) {
            // 将 gradVec 设置为 0
            for (int64_t v = 0; v < vocabSize_; ++v) {
                gradVec.SetValue(v, 0.0f);
            }
            AscendC::DataCopyPad(gradGm[offset], gradVec, copyOutParams);
        } else {
            // c = alpha(t, u) + loss = alpha(t, u) - beta(0, 0)
            float c = alpha + loss;
            
            // 获取目标 label
            int32_t targetLabel = (u < U - 1) ? GetTargetLabel(sample, u) : -1;
            
            // 对于 log-softmax 的情况，梯度计算逻辑：
            // - blank (t < T-1): grad = -exp(log_prob[blank] + alpha + beta(t+1,u) - beta(0,0))
            // - symbol (u < U-1): grad = -exp(log_prob[symbol] + alpha + beta(t,u+1) - beta(0,0))
            // - 最后的 blank (t==T-1, u==U-1): grad = -exp(log_prob[blank] + alpha - beta(0,0))
            // - 其他词: grad = 0
            
            // 初始化梯度向量为 0
            for (int64_t v = 0; v < vocabSizeAligned_; ++v) {
                gradVec.SetValue(v, 0.0f);
            }
            
            // 计算 blank 的梯度
            float logPBlank = logProbVec.GetValue(blankIdx_);
            float gBlank = logPBlank + c;
            
            if (t == T - 1 && u == U - 1) {
                // 最后一个 blank 转移
                float gradBlank = -ScalarExp(gBlank);
                gradVec.SetValue(blankIdx_, gradBlank);
            } else if (t < T - 1) {
                // 非最后一行，需要加 beta(t+1, u)
                int64_t offsetNextT = GetPosOffset(sample, t + 1, u);
                float betaNextT = betaGm.GetValue(offsetNextT / vocabSize_);
                float gradBlank = -ScalarExp(gBlank + betaNextT);
                gradVec.SetValue(blankIdx_, gradBlank);
            }
            // 否则 t == T-1 但 u < U-1，blank 的梯度为 0
            
            // 计算 symbol 的梯度
            if (u < U - 1 && targetLabel >= 0 && targetLabel < vocabSize_) {
                float logPLabel = logProbVec.GetValue(targetLabel);
                float gLabel = logPLabel + c;
                int64_t offsetNextU = GetPosOffset(sample, t, u + 1);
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
        
        // 更新 sample, t, u, T, U
        if (u < U - 1) {
            ++u;
        } else if (t < T - 1) {
            ++t;
            u = 0;
        } else {
            // 移动到下一个 sample
            ++sample;
            if (sample < batchSize_) {
                T = logitLengthsGm.GetValue(sample);
                U = targetLengthsGm.GetValue(sample) + 1;
                t = 0;
                u = 0;
                // 更新 beta(0, 0)
                offset00 = GetPosOffset(sample, 0, 0);
                beta00 = betaGm.GetValue(offset00 / vocabSize_);
            }
        }
    }
}

__aicore__ inline void OptimizedTransducer::Process()
{
    ComputeLogSoftmax();
    SyncAll();
    
    ComputeAlpha();
    SyncAll();
    
    if (clamp_ == -2.0f) {
        return;
    }
    
    ComputeBeta();
    SyncAll();

    ComputeGrad();
}

} // namespace NsOptimizedTransducer
#endif // __OPTIMIZED_TRANSDUCER_H__