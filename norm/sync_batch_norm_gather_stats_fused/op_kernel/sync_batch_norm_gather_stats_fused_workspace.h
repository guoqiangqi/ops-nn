/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SYNC_BATCH_NORM_GATHER_STATS_FUSED_WORKSPACE_H
#define SYNC_BATCH_NORM_GATHER_STATS_FUSED_WORKSPACE_H

#include "kernel_operator.h"

using namespace AscendC;

template <typename T>
class SyncBatchNormGatherStatsFusedWorkspace {
public:
    __aicore__ inline SyncBatchNormGatherStatsFusedWorkspace() {}
    
    __aicore__ inline void Init(
        GM_ADDR mean, GM_ADDR invstd, GM_ADDR counts, GM_ADDR runningVar,
        GM_ADDR meanAllOut, GM_ADDR invstdAllOut, GM_ADDR runningVarOut,
        GM_ADDR workspace, GM_ADDR tiling, TPipe* pipe);
    
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessNLoop();
    __aicore__ inline void ProcessCBatch(int64_t n, int64_t cBatchIdx, int64_t curC);
    __aicore__ inline void SaveToWorkspace();
    __aicore__ inline void SyncAndAggregate();
    __aicore__ inline void ComputeFinalResults();
    __aicore__ inline void OutputToGM();
    
    __aicore__ inline int64_t CeilDiv(int64_t value, int64_t factor) {
        return factor == 0 ? value : (value + factor - 1) / factor;
    }
    __aicore__ inline int64_t CeilAlign(int64_t value, int64_t alignment) {
        return CeilDiv(value, alignment) * alignment;
    }

private:
    TPipe* pipe_;
    
    const SyncBatchNormGatherStatsFusedTilingDataWorkspace* tilingData_;
    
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
    
    int64_t myNStart_;
    int64_t myNLength_;
    
    GlobalTensor<T> meanGm_;
    GlobalTensor<T> invstdGm_;
    GlobalTensor<float> countGm_;
    GlobalTensor<T> runningVarGm_;
    GlobalTensor<T> meanAllOutGm_;
    GlobalTensor<T> invstdAllOutGm_;
    GlobalTensor<T> runningVarOutGm_;
    GlobalTensor<float> workspaceGm_;
    
    TBuf<QuePosition::VECCALC> meanSumBuf_;
    TBuf<QuePosition::VECCALC> varSumBuf_;
    TBuf<QuePosition::VECCALC> onesBuf_;
    TBuf<QuePosition::VECCALC> countBuf_;
    TBuf<QuePosition::VECCALC> tmpBuf_;
    
    TQue<QuePosition::VECCALC, 1> meanQueue_;
    TQue<QuePosition::VECCALC, 1> invstdQueue_;
    TQue<QuePosition::VECCALC, 1> meanFp32Queue_;
    TQue<QuePosition::VECCALC, 1> invstdFp32Queue_;
};

template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsFusedWorkspace<T>::Init(
    GM_ADDR mean, GM_ADDR invstd, GM_ADDR counts, GM_ADDR runningVar,
    GM_ADDR meanAllOut, GM_ADDR invstdAllOut, GM_ADDR runningVarOut,
    GM_ADDR workspace, GM_ADDR tiling, TPipe* pipe)
{
    pipe_ = pipe;
    
    GET_TILING_DATA_WITH_STRUCT(SyncBatchNormGatherStatsFusedTilingDataWorkspace, tilingDataIn, tiling);
    tilingData_ = &tilingDataIn;
    
    nLength_ = tilingData_->get_nLength();
    cLength_ = tilingData_->get_cLength();
    cAlign_ = tilingData_->get_cAlign();
    nAlign_ = tilingData_->get_nAlign();
    blockFormer_ = tilingData_->get_blockFormer();
    blockNum_ = tilingData_->get_blockNum();
    blockTail_ = tilingData_->get_blockTail();
    ubFormer_ = tilingData_->get_ubFormer();
    ubLoop_ = tilingData_->get_ubLoop();
    ubTail_ = tilingData_->get_ubTail();
    momentum_ = tilingData_->get_momentum();
    eps_ = tilingData_->get_eps();
    
    int32_t blockIdx = GetBlockIdx();
    myNStart_ = blockIdx * blockFormer_;
    myNLength_ = (blockIdx == blockNum_ - 1) ? blockTail_ : blockFormer_;
    
    meanGm_.SetGlobalBuffer((__gm__ T*)mean + myNStart_ * cLength_, nLength_ * cLength_);
    invstdGm_.SetGlobalBuffer((__gm__ T*)invstd + myNStart_ * cLength_, nLength_ * cLength_);
    countGm_.SetGlobalBuffer((__gm__ float*)counts, nLength_);
    runningVarGm_.SetGlobalBuffer((__gm__ T*)runningVar, cLength_);
    meanAllOutGm_.SetGlobalBuffer((__gm__ T*)meanAllOut, cLength_);
    invstdAllOutGm_.SetGlobalBuffer((__gm__ T*)invstdAllOut, cLength_);
    runningVarOutGm_.SetGlobalBuffer((__gm__ T*)runningVarOut, cLength_);
    workspaceGm_.SetGlobalBuffer((__gm__ float*)workspace, 16 * 1024 * 1024 / sizeof(float));
    
    int64_t meanBufSize = ubFormer_ * sizeof(T);
    int64_t invstdBufSize = ubFormer_ * sizeof(T);
    int64_t castBufSize = ubFormer_ * sizeof(float);
    
    pipe_->InitBuffer(meanSumBuf_, cAlign_ * sizeof(float));
    pipe_->InitBuffer(varSumBuf_, cAlign_ * sizeof(float));
    pipe_->InitBuffer(onesBuf_, cAlign_ * sizeof(float));
    pipe_->InitBuffer(countBuf_, sizeof(float));
    pipe_->InitBuffer(tmpBuf_, cAlign_ * sizeof(float));
    
    pipe_->InitBuffer(meanQueue_, 1, meanBufSize);
    pipe_->InitBuffer(invstdQueue_, 1, invstdBufSize);
    if constexpr (!IsSameType<T, float>::value) {
        pipe_->InitBuffer(meanFp32Queue_, 1, castBufSize);
        pipe_->InitBuffer(invstdFp32Queue_, 1, castBufSize);
    }
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsFusedWorkspace<T>::Process()
{
    if (GetBlockIdx() >= blockNum_) {
        return;
    }
    
    LocalTensor<float> meanSum = meanSumBuf_.Get<float>();
    LocalTensor<float> varSum = varSumBuf_.Get<float>();
    LocalTensor<float> ones = onesBuf_.Get<float>();
    
    Duplicate(meanSum, 0.0f, cAlign_);
    Duplicate(varSum, 0.0f, cAlign_);
    Duplicate(ones, 1.0f, cAlign_);
    
    ProcessNLoop();
    
    SaveToWorkspace();
    
    SyncAndAggregate();
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsFusedWorkspace<T>::ProcessNLoop()
{
    LocalTensor<float> meanSum = meanSumBuf_.Get<float>();
    LocalTensor<float> varSum = varSumBuf_.Get<float>();
    LocalTensor<float> ones = onesBuf_.Get<float>();
    LocalTensor<float> tmp = tmpBuf_.Get<float>();
    
    float countSum = 0.0f;
    
    for (int64_t n = 0; n < myNLength_; n++) {
        int64_t nIdx = myNStart_ + n;
        
        LocalTensor<float> countN = countBuf_.Get<float>();
        DataCopy(countN, countGm_[nIdx], 1);
        float countVal = countN.GetValue(0);
        countSum += countVal;
        
        for (int64_t cBatchIdx = 0; cBatchIdx < ubLoop_; cBatchIdx++) {
            int64_t curC = (cBatchIdx == ubLoop_ - 1) ? ubTail_ : ubFormer_;
            int64_t cStart = cBatchIdx * ubFormer_;
            
            ProcessCBatch(n, cBatchIdx, curC);
            
            LocalTensor<T> meanBatch = meanQueue_.DeQue<T>();
            LocalTensor<T> invstdBatch = invstdQueue_.DeQue<T>();
            
            LocalTensor<float> meanFp32;
            LocalTensor<float> invstdFp32;
            
            if constexpr (IsSameType<T, float>::value) {
                meanFp32 = meanBatch;
                invstdFp32 = invstdBatch;
            } else {
                meanFp32 = meanFp32Queue_.DeQue<float>();
                invstdFp32 = invstdFp32Queue_.DeQue<float>();
            }
            
            Muls(tmp, meanFp32, countVal, curC);
            
            LocalTensor<float> meanSumPart = meanSum[cStart];
            Add(meanSumPart, meanSumPart, tmp, curC);
            
            Mul(tmp, invstdFp32, invstdFp32, curC);
            Div(tmp, ones[cStart], tmp, curC);
            Muls(tmp, tmp, countVal, curC);
            
            LocalTensor<float> varSumPart = varSum[cStart];
            Add(varSumPart, varSumPart, tmp, curC);
            
            meanQueue_.FreeTensor(meanBatch);
            invstdQueue_.FreeTensor(invstdBatch);
            if constexpr (!IsSameType<T, float>::value) {
                meanFp32Queue_.FreeTensor(meanFp32);
                invstdFp32Queue_.FreeTensor(invstdFp32);
            }
        }
    }
    
    LocalTensor<float> countSumTensor = countBuf_.Get<float>();
    Duplicate(countSumTensor, countSum, 1);
    
    int64_t coreOffset = 4 + cAlign_ * 4 * 2;
    int64_t myCoreId = GetBlockIdx();
    DataCopy(workspaceGm_[myCoreId * coreOffset / sizeof(float)], countSumTensor, 1);
    DataCopy(workspaceGm_[myCoreId * coreOffset / sizeof(float) + 1], meanSum, cAlign_);
    DataCopy(workspaceGm_[myCoreId * coreOffset / sizeof(float) + 1 + cAlign_], varSum, cAlign_);
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsFusedWorkspace<T>::ProcessCBatch(
    int64_t n, int64_t cBatchIdx, int64_t curC)
{
    int64_t nIdx = myNStart_ + n;
    int64_t cStart = cBatchIdx * ubFormer_;
    
    LocalTensor<T> meanBatch = meanQueue_.AllocTensor<T>();
    LocalTensor<T> invstdBatch = invstdQueue_.AllocTensor<T>();
    
    DataCopy(meanBatch, meanGm_[nIdx * cLength_ + cStart], curC);
    DataCopy(invstdBatch, invstdGm_[nIdx * cLength_ + cStart], curC);
    
    meanQueue_.EnQue(meanBatch);
    invstdQueue_.EnQue(invstdBatch);
    
    if constexpr (!IsSameType<T, float>::value) {
        meanBatch = meanQueue_.DeQue<T>();
        invstdBatch = invstdQueue_.DeQue<T>();
        
        LocalTensor<float> meanFp32 = meanFp32Queue_.AllocTensor<float>();
        LocalTensor<float> invstdFp32 = invstdFp32Queue_.AllocTensor<float>();
        
        Cast(meanFp32, meanBatch, RoundMode::CAST_NONE, curC);
        Cast(invstdFp32, invstdBatch, RoundMode::CAST_NONE, curC);
        
        meanFp32Queue_.EnQue(meanFp32);
        invstdFp32Queue_.EnQue(invstdFp32);
        
        meanQueue_.EnQue(meanBatch);
        invstdQueue_.EnQue(invstdBatch);
    }
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsFusedWorkspace<T>::SaveToWorkspace()
{
    CrossCoreSetFlag<0x0, PIPE_MTE3>(SYNC_AIV_ONLY_ALL);
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsFusedWorkspace<T>::SyncAndAggregate()
{
    CrossCoreWaitFlag(SYNC_AIV_ONLY_ALL);
    PipeBarrier<PIPE_ALL>();
    
    if (GetBlockIdx() == 0) {
        ComputeFinalResults();
        OutputToGM();
    }
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsFusedWorkspace<T>::ComputeFinalResults()
{
    int64_t coreOffset = 4 + cAlign_ * 4 * 2;
    
    LocalTensor<float> meanSumTotal = meanSumBuf_.Get<float>();
    LocalTensor<float> varSumTotal = varSumBuf_.Get<float>();
    LocalTensor<float> tmp = tmpBuf_.Get<float>();
    LocalTensor<float> ones = onesBuf_.Get<float>();
    
    Duplicate(meanSumTotal, 0.0f, cAlign_);
    Duplicate(varSumTotal, 0.0f, cAlign_);
    float countSumTotal = 0.0f;
    
    for (int64_t k = 0; k < blockNum_; k++) {
        float countN = workspaceGm_.GetValue(k * coreOffset / sizeof(float));
        countSumTotal += countN;
        
        LocalTensor<float> meanSumK = tmpBuf_.Get<float>();
        LocalTensor<float> varSumK = tmpBuf_.Get<float>(cAlign_ * sizeof(float));
        
        DataCopy(meanSumK, workspaceGm_[k * coreOffset / sizeof(float) + 1], cAlign_);
        DataCopy(varSumK, workspaceGm_[k * coreOffset / sizeof(float) + 1 + cAlign_], cAlign_);
        
        Add(meanSumTotal, meanSumTotal, meanSumK, cAlign_);
        Add(varSumTotal, varSumTotal, varSumK, cAlign_);
    }
    
    LocalTensor<float> meanAll = meanFp32Queue_.AllocTensor<float>();
    LocalTensor<float> invstdAll = invstdFp32Queue_.AllocTensor<float>();
    
    float invCountSum = 1.0f / countSumTotal;
    Muls(meanAll, meanSumTotal, invCountSum, cAlign_);
    
    Duplicate(invstdAll, countSumTotal, cAlign_);
    Adds(tmp, varSumTotal, eps_, cAlign_);
    Div(invstdAll, invstdAll, tmp, cAlign_);
    Sqrt(invstdAll, invstdAll, cAlign_);
    
    LocalTensor<float> runningVarOut = tmpBuf_.Get<float>();
    
    LocalTensor<float> runningVarFp32;
    if constexpr (IsSameType<T, float>::value) {
        DataCopy(runningVarFp32, runningVarGm_, cAlign_);
    } else {
        runningVarFp32 = tmpBuf_.Get<float>(2 * cAlign_ * sizeof(float));
        LocalTensor<T> runningVarHalf = meanQueue_.AllocTensor<T>();
        DataCopy(runningVarHalf, runningVarGm_, cAlign_);
        Cast(runningVarFp32, runningVarHalf, RoundMode::CAST_NONE, cAlign_);
        meanQueue_.FreeTensor(runningVarHalf);
    }
    
    float oneMinusMomentum = 1.0f - momentum_;
    Muls(tmp, runningVarFp32, oneMinusMomentum, cAlign_);
    
    LocalTensor<float> varAvg = tmpBuf_.Get<float>(3 * cAlign_ * sizeof(float));
    Muls(varAvg, varSumTotal, momentum_ * invCountSum, cAlign_);
    Add(runningVarOut, tmp, varAvg, cAlign_);
    
    meanFp32Queue_.EnQue(meanAll);
    invstdFp32Queue_.EnQue(invstdAll);
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsFusedWorkspace<T>::OutputToGM()
{
    LocalTensor<float> meanAll = meanFp32Queue_.DeQue<float>();
    LocalTensor<float> invstdAll = invstdFp32Queue_.DeQue<float>();
    LocalTensor<float> runningVarOut = tmpBuf_.Get<float>();
    
    if constexpr (IsSameType<T, float>::value) {
        DataCopy(meanAllOutGm_, meanAll, cAlign_);
        DataCopy(invstdAllOutGm_, invstdAll, cAlign_);
        DataCopy(runningVarOutGm_, runningVarOut, cAlign_);
    } else {
        LocalTensor<T> meanOut = meanQueue_.AllocTensor<T>();
        LocalTensor<T> invstdOut = invstdQueue_.AllocTensor<T>();
        LocalTensor<T> runningVarOutHalf = meanQueue_.AllocTensor<T>();
        
        Cast(meanOut, meanAll, RoundMode::CAST_NONE, cAlign_);
        Cast(invstdOut, invstdAll, RoundMode::CAST_NONE, cAlign_);
        Cast(runningVarOutHalf, runningVarOut, RoundMode::CAST_NONE, cAlign_);
        
        DataCopy(meanAllOutGm_, meanOut, cAlign_);
        DataCopy(invstdAllOutGm_, invstdOut, cAlign_);
        DataCopy(runningVarOutGm_, runningVarOutHalf, cAlign_);
        
        meanQueue_.FreeTensor(meanOut);
        invstdQueue_.FreeTensor(invstdOut);
        meanQueue_.FreeTensor(runningVarOutHalf);
    }
}

#endif // SYNC_BATCH_NORM_GATHER_STATS_FUSED_WORKSPACE_H