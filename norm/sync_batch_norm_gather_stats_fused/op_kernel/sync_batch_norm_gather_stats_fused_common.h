/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file without the compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SYNC_BATCH_NORM_GATHER_STATS_FUSED_COMMON_H
#define SYNC_BATCH_NORM_GATHER_STATS_FUSED_COMMON_H

#include "kernel_operator.h"

using namespace AscendC;

template <typename T>
class SyncBatchNormGatherStatsFusedCommon {
public:
    __aicore__ inline SyncBatchNormGatherStatsFusedCommon() {}
    
    __aicore__ inline void Init(
        GM_ADDR mean, GM_ADDR invstd, GM_ADDR counts, GM_ADDR runningVar,
        GM_ADDR meanAllOut, GM_ADDR invstdAllOut, GM_ADDR runningVarOut,
        GM_ADDR workspace, GM_ADDR tiling, TPipe* pipe);
    
    __aicore__ inline void Process();

private:
    __aicore__ inline void ComputeGlobalMean(int64_t cStart, int64_t curC);
    __aicore__ inline void ComputeVarianceWithCorrection(int64_t cStart, int64_t curC);
    __aicore__ inline void OutputResults(int64_t cStart, int64_t curC);
    
    __aicore__ inline int64_t CeilDiv(int64_t value, int64_t factor) {
        return factor == 0 ? value : (value + factor - 1) / factor;
    }
    __aicore__ inline int64_t CeilAlign(int64_t value, int64_t alignment) {
        return CeilDiv(value, alignment) * alignment;
    }

private:
    TPipe* pipe_;
    
    const SyncBatchNormGatherStatsFusedTilingDataCommon* tilingData_;
    
    int64_t nLength_;
    int64_t cLength_;
    int64_t cAlign_;
    int64_t nAlign_;
    int64_t blockFormer_;
    int64_t blockNum_;
    int64_t blockTail_;
    int64_t ubFormer_;
    int64_t ubLoop_;
    int64_t ubTail_;
    float momentum_;
    float eps_;
    
    int64_t myCStart_;
    int64_t myCLength_;
    
    GlobalTensor<T> meanGm_;
    GlobalTensor<T> invstdGm_;
    GlobalTensor<float> countGm_;
    GlobalTensor<T> runningVarGm_;
    GlobalTensor<T> meanAllOutGm_;
    GlobalTensor<T> invstdAllOutGm_;
    GlobalTensor<T> runningVarOutGm_;
    
    TBuf<QuePosition::VECCALC> countBuf_;
    TBuf<QuePosition::VECCALC> meanAllBuf_;
    TBuf<QuePosition::VECCALC> varSumBuf_;
    TBuf<QuePosition::VECCALC> tmpBuf_;
    TBuf<QuePosition::VECCALC> runningVarInBuf_;
    
    TQue<QuePosition::VECCALC, 1> meanQueue_;
    TQue<QuePosition::VECCALC, 1> invstdQueue_;
    TQue<QuePosition::VECCALC, 1> castMeanQueue_;
    TQue<QuePosition::VECCALC, 1> castInvstdQueue_;
};

template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsFusedCommon<T>::Init(
    GM_ADDR mean, GM_ADDR invstd, GM_ADDR counts, GM_ADDR runningVar,
    GM_ADDR meanAllOut, GM_ADDR invstdAllOut, GM_ADDR runningVarOut,
    GM_ADDR workspace, GM_ADDR tiling, TPipe* pipe)
{
    pipe_ = pipe;
    
    GET_TILING_DATA_WITH_STRUCT(SyncBatchNormGatherStatsFusedTilingDataCommon, tilingDataIn, tiling);
    tilingData_ = &tilingDataIn;
    
    nLength_ = tilingData_->get_nLength();
    cLength_ = tilingData_->get_cLength();
    cAlign_ = tilingData_->get_cAlign();
    nAlign_ = tilingData_->get_nAlign();
    blockFormer_ = tilingData_->get_blockFormer();
    blockNum_ = tilingData_->get_blockNum();
    blockTail_ = tilingData_->get_blockTail();
    momentum_ = tilingData_->get_momentum();
    eps_ = tilingData_->get_eps();
    
    int32_t blockIdx = GetBlockIdx();
    myCStart_ = blockIdx * blockFormer_;
    myCLength_ = (blockIdx == blockNum_ - 1) ? blockTail_ : blockFormer_;
    
    ubFormer_ = tilingData_->get_ubFormer();
    ubLoop_ = (blockIdx == blockNum_ - 1) ? tilingData_->get_ubLoopOfTailBlock() : tilingData_->get_ubLoopOfFormerBlock();
    ubTail_ = (blockIdx == blockNum_ - 1) ? tilingData_->get_ubTailOfTailBlock() : tilingData_->get_ubTailOfFormerBlock();
    
    int64_t dtypeSize = sizeof(T);
    int64_t curCAlign = CeilAlign(myCLength_, 8);
    
    meanGm_.SetGlobalBuffer((__gm__ T*)mean);
    invstdGm_.SetGlobalBuffer((__gm__ T*)invstd);
    countGm_.SetGlobalBuffer((__gm__ float*)counts);
    runningVarGm_.SetGlobalBuffer((__gm__ T*)runningVar);
    meanAllOutGm_.SetGlobalBuffer((__gm__ T*)meanAllOut);
    invstdAllOutGm_.SetGlobalBuffer((__gm__ T*)invstdAllOut);
    runningVarOutGm_.SetGlobalBuffer((__gm__ T*)runningVarOut);
    
    pipe_->InitBuffer(countBuf_, nAlign_ * sizeof(float));
    pipe_->InitBuffer(meanAllBuf_, curCAlign * sizeof(float));
    pipe_->InitBuffer(varSumBuf_, curCAlign * sizeof(float));
    pipe_->InitBuffer(tmpBuf_, curCAlign * sizeof(float) * 4);
    pipe_->InitBuffer(runningVarInBuf_, curCAlign * sizeof(T));
    
    pipe_->InitBuffer(meanQueue_, 1, curCAlign * dtypeSize);
    pipe_->InitBuffer(invstdQueue_, 1, curCAlign * dtypeSize);
    if constexpr (!IsSameType<T, float>::value) {
        pipe_->InitBuffer(castMeanQueue_, 1, curCAlign * sizeof(float));
        pipe_->InitBuffer(castInvstdQueue_, 1, curCAlign * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsFusedCommon<T>::Process()
{
    if (GetBlockIdx() >= blockNum_) {
        return;
    }
    
    LocalTensor<float> countUb = countBuf_.Get<float>();
    DataCopy(countUb, countGm_, nLength_);
    PipeBarrier<PIPE_MTE2>();
    
    for (int64_t batchIdx = 0; batchIdx < ubLoop_; batchIdx++) {
        int64_t curC = (batchIdx == ubLoop_ - 1) ? ubTail_ : ubFormer_;
        int64_t cStart = myCStart_ + batchIdx * ubFormer_;
        
        ComputeGlobalMean(cStart, curC);
        ComputeVarianceWithCorrection(cStart, curC);
        OutputResults(cStart, curC);
    }
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsFusedCommon<T>::ComputeGlobalMean(
    int64_t cStart, int64_t curC)
{
    int64_t curCAlign = CeilAlign(curC, 8);
    
    LocalTensor<float> countUb = countBuf_.Get<float>();
    LocalTensor<float> meanAll = meanAllBuf_.Get<float>();
    LocalTensor<float> tmp = tmpBuf_.Get<float>();
    
    Duplicate(meanAll, 0.0f, curCAlign);
    
    float countSum = 0.0f;
    for (int64_t n = 0; n < nLength_; n++) {
        countSum += countUb[n];
        
        LocalTensor<T> meanSample = meanQueue_.AllocTensor<T>();
        DataCopy(meanSample, meanGm_[n * cLength_ + cStart], curCAlign);
        meanQueue_.EnQue(meanSample);
        meanSample = meanQueue_.DeQue<T>();
        
        LocalTensor<float> meanFp32;
        if constexpr (IsSameType<T, float>::value) {
            meanFp32 = meanSample.ReinterpretCast<float>();
        } else {
            meanFp32 = castMeanQueue_.AllocTensor<float>();
            Cast(meanFp32, meanSample, RoundMode::CAST_NONE, curCAlign);
        }
        
        PipeBarrier<PIPE_V>();
        
        float countN = countUb[n];
        Muls(tmp, meanFp32, countN, curCAlign);
        Add(meanAll, meanAll, tmp, curCAlign);
        
        meanQueue_.FreeTensor(meanSample);
        if constexpr (!IsSameType<T, float>::value) {
            castMeanQueue_.FreeTensor(meanFp32);
        }
    }
    
    PipeBarrier<PIPE_V>();
    
    Duplicate(tmp, countSum, curCAlign);
    Div(meanAll, meanAll, tmp, curCAlign);
    
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsFusedCommon<T>::ComputeVarianceWithCorrection(
    int64_t cStart, int64_t curC)
{
    int64_t curCAlign = CeilAlign(curC, 8);
    
    LocalTensor<float> countUb = countBuf_.Get<float>();
    LocalTensor<float> meanAll = meanAllBuf_.Get<float>();
    LocalTensor<float> varSum = varSumBuf_.Get<float>();
    LocalTensor<float> tmp0 = tmpBuf_.Get<float>();
    LocalTensor<float> tmp1 = tmpBuf_.Get<float>(curCAlign * sizeof(float));
    LocalTensor<float> tmp2 = tmpBuf_.Get<float>(2 * curCAlign * sizeof(float));
    LocalTensor<float> tmp3 = tmpBuf_.Get<float>(3 * curCAlign * sizeof(float));
    
    Duplicate(varSum, 0.0f, curCAlign);
    
    for (int64_t n = 0; n < nLength_; n++) {
        float countN = countUb[n];
        
        LocalTensor<T> meanSample = meanQueue_.AllocTensor<T>();
        LocalTensor<T> invstdSample = invstdQueue_.AllocTensor<T>();
        DataCopy(meanSample, meanGm_[n * cLength_ + cStart], curCAlign);
        DataCopy(invstdSample, invstdGm_[n * cLength_ + cStart], curCAlign);
        meanQueue_.EnQue(meanSample);
        invstdQueue_.EnQue(invstdSample);
        meanSample = meanQueue_.DeQue<T>();
        invstdSample = invstdQueue_.DeQue<T>();
        
        LocalTensor<float> meanFp32;
        LocalTensor<float> invstdFp32;
        if constexpr (IsSameType<T, float>::value) {
            meanFp32 = meanSample.ReinterpretCast<float>();
            invstdFp32 = invstdSample.ReinterpretCast<float>();
        } else {
            meanFp32 = castMeanQueue_.AllocTensor<float>();
            invstdFp32 = castInvstdQueue_.AllocTensor<float>();
            Cast(meanFp32, meanSample, RoundMode::CAST_NONE, curCAlign);
            Cast(invstdFp32, invstdSample, RoundMode::CAST_NONE, curCAlign);
        }
        
        PipeBarrier<PIPE_V>();
        
        Duplicate(tmp0, 1.0f, curCAlign);
        Mul(tmp1, invstdFp32, invstdFp32, curCAlign);
        Div(tmp1, tmp0, tmp1, curCAlign);
        Adds(tmp1, tmp1, -eps_, curCAlign);
        
        Sub(tmp2, meanFp32, meanAll, curCAlign);
        Mul(tmp2, tmp2, tmp2, curCAlign);
        Add(tmp1, tmp1, tmp2, curCAlign);
        
        Muls(tmp1, tmp1, countN, curCAlign);
        Add(varSum, varSum, tmp1, curCAlign);
        
        meanQueue_.FreeTensor(meanSample);
        invstdQueue_.FreeTensor(invstdSample);
        if constexpr (!IsSameType<T, float>::value) {
            castMeanQueue_.FreeTensor(meanFp32);
            castInvstdQueue_.FreeTensor(invstdFp32);
        }
    }
    
    PipeBarrier<PIPE_V>();
    
    float countSum = 0.0f;
    for (int64_t n = 0; n < nLength_; n++) {
        countSum += countUb[n];
    }
    
    Duplicate(tmp0, countSum, curCAlign);
    Div(tmp1, varSum, tmp0, curCAlign);
    Adds(tmp1, tmp1, eps_, curCAlign);
    Sqrt(tmp1, tmp1, curCAlign);
    Duplicate(tmp2, 1.0f, curCAlign);
    Div(tmp1, tmp2, tmp1, curCAlign);
    
    Duplicate(tmp3, countSum - 1.0f, curCAlign);
    Div(tmp2, varSum, tmp3, curCAlign);
    
    DataCopy(meanAllOutGm_[cStart], meanAll, curCAlign);
    
    if constexpr (IsSameType<T, float>::value) {
        DataCopy(invstdAllOutGm_[cStart], tmp1, curCAlign);
        LocalTensor<float> runningVarFp32 = tmp3;
        DataCopy(runningVarFp32, runningVarGm_[cStart], curCAlign);
        
        Muls(tmp3, runningVarFp32, 1.0f - momentum_, curCAlign);
        Muls(tmp0, tmp2, momentum_, curCAlign);
        Add(tmp3, tmp3, tmp0, curCAlign);
        
        DataCopy(runningVarOutGm_[cStart], tmp3, curCAlign);
    } else {
        LocalTensor<T> invstdOut = meanQueue_.AllocTensor<T>();
        Cast(invstdOut, tmp1, RoundMode::CAST_NONE, curCAlign);
        DataCopy(invstdAllOutGm_[cStart], invstdOut, curCAlign);
        meanQueue_.FreeTensor(invstdOut);
        
        LocalTensor<T> runningVarIn = runningVarInBuf_.Get<T>();
        DataCopy(runningVarIn, runningVarGm_[cStart], curCAlign);
        
        LocalTensor<float> runningVarFp32;
        if constexpr (!IsSameType<T, float>::value) {
            runningVarFp32 = castMeanQueue_.AllocTensor<float>();
            Cast(runningVarFp32, runningVarIn, RoundMode::CAST_NONE, curCAlign);
        }
        
        Muls(runningVarFp32, runningVarFp32, 1.0f - momentum_, curCAlign);
        Muls(tmp0, tmp2, momentum_, curCAlign);
        Add(runningVarFp32, runningVarFp32, tmp0, curCAlign);
        
        LocalTensor<T> runningVarOut = invstdQueue_.AllocTensor<T>();
        Cast(runningVarOut, runningVarFp32, RoundMode::CAST_NONE, curCAlign);
        DataCopy(runningVarOutGm_[cStart], runningVarOut, curCAlign);
        
        invstdQueue_.FreeTensor(runningVarOut);
        if constexpr (!IsSameType<T, float>::value) {
            castMeanQueue_.FreeTensor(runningVarFp32);
        }
    }
    
    PipeBarrier<PIPE_MTE3>();
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsFusedCommon<T>::OutputResults(
    int64_t cStart, int64_t curC)
{
}

#endif // SYNC_BATCH_NORM_GATHER_STATS_FUSED_COMMON_H