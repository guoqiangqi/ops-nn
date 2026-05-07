/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SYNC_BATCH_NORM_GATHER_STATS_FUSED_IMPL_H
#define SYNC_BATCH_NORM_GATHER_STATS_FUSED_IMPL_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "sync_batch_norm_gather_stats_fused_base.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"

namespace SyncBatchNormGatherStatsFused {

constexpr int64_t VL_FP32 = 64;

template <typename T>
class SyncBatchNormGatherStatsFusedImpl : public SyncBatchNormGatherStatsFusedBase {
public:
    __aicore__ inline SyncBatchNormGatherStatsFusedImpl(
        const SyncBatchNormGatherStatsFusedTilingData* tilingData, TPipe* pipe);
    
    __aicore__ inline void Init(
        GM_ADDR mean, GM_ADDR invstd, GM_ADDR counts, GM_ADDR runningMean, GM_ADDR runningVar,
        GM_ADDR meanAllOut, GM_ADDR invstdAllOut, GM_ADDR runningVarOut);
    
    __aicore__ inline void Process();

private:
    __aicore__ inline void LoadTileCData(int64_t cStart, int64_t actualTileC);
    __aicore__ inline float ComputeCountSum();
    __aicore__ inline void ComputeMeanAll(int64_t actualTileC, float countSum);
    __aicore__ inline void ComputeVarSumAndInvstdAll(int64_t actualTileC, float countSum);
    __aicore__ inline void ComputeRunningVarOut(int64_t actualTileC, float countSum);
    __aicore__ inline void StoreResults(int64_t cStart, int64_t actualTileC);
    
    __aicore__ inline int64_t AlignUp(int64_t val, int64_t align) {
        return (val + align - 1) / align * align;
    }
    __aicore__ inline int64_t Min(int64_t a, int64_t b) {
        return a < b ? a : b;
    }

private:
    const SyncBatchNormGatherStatsFusedTilingData* td_;
    TPipe* pipe_;
    
    int64_t nLength_;
    int64_t cLength_;
    int64_t tileC_;
    int64_t nAlign_;
    int64_t myCStart_;
    int64_t myCTiles_;
    int64_t myCTail_;
    float momentum_;
    float eps_;
    
    GlobalTensor<T> meanGm_;
    GlobalTensor<T> invstdGm_;
    GlobalTensor<float> countGm_;
    GlobalTensor<T> runningVarGm_;
    GlobalTensor<T> meanAllOutGm_;
    GlobalTensor<T> invstdAllOutGm_;
    GlobalTensor<T> runningVarOutGm_;
    
    TBuf<QuePosition::VECCALC> countBuf_;
    TBuf<QuePosition::VECCALC> meanBuf_;
    TBuf<QuePosition::VECCALC> invstdBuf_;
    TBuf<QuePosition::VECCALC> meanFp32Buf_;
    TBuf<QuePosition::VECCALC> invstdFp32Buf_;
    TBuf<QuePosition::VECCALC> runningVarBuf_;
    TBuf<QuePosition::VECCALC> runningVarFp32Buf_;
    TBuf<QuePosition::VECCALC> meanAllBuf_;
    TBuf<QuePosition::VECCALC> invstdAllBuf_;
    TBuf<QuePosition::VECCALC> varSumBuf_;
    TBuf<QuePosition::VECCALC> runningVarOutBuf_;
    TBuf<QuePosition::VECCALC> tmpBuf_;
    TBuf<QuePosition::VECCALC> onesBuf_;
};

template <typename T>
__aicore__ inline SyncBatchNormGatherStatsFusedImpl<T>::SyncBatchNormGatherStatsFusedImpl(
    const SyncBatchNormGatherStatsFusedTilingData* tilingData, TPipe* pipe)
{
    td_ = tilingData;
    pipe_ = pipe;
    
    nLength_ = tilingData->nLength;
    cLength_ = tilingData->cLength;
    tileC_ = tilingData->tileC;
    nAlign_ = AlignUp(nLength_, VL_FP32);
    momentum_ = tilingData->momentum;
    eps_ = tilingData->eps;
    
    int32_t blockIdx = GetBlockIdx();
    int32_t usedCoreNum = static_cast<int32_t>(tilingData->usedCoreNum);
    
    if (blockIdx >= usedCoreNum) {
        myCTiles_ = 0;
        return;
    }
    
    int32_t cPerCore = static_cast<int32_t>(tilingData->cPerCore);
    int32_t cTailCoreTiles = static_cast<int32_t>(tilingData->cTailCoreTiles);
    
    myCStart_ = blockIdx * cPerCore;
    bool isTailCore = (blockIdx == usedCoreNum - 1);
    myCTiles_ = isTailCore ? cTailCoreTiles : cPerCore;
    myCTail_ = (myCStart_ + myCTiles_ - 1) * tileC_ + tilingData->cTail > cLength_ 
               ? cLength_ - (myCStart_ + myCTiles_ - 1) * tileC_ : tileC_;
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsFusedImpl<T>::Init(
    GM_ADDR mean, GM_ADDR invstd, GM_ADDR counts, GM_ADDR runningMean, GM_ADDR runningVar,
    GM_ADDR meanAllOut, GM_ADDR invstdAllOut, GM_ADDR runningVarOut)
{
    meanGm_.SetGlobalBuffer((__gm__ T*)mean + myCStart_ * tileC_ * nLength_, nLength_ * cLength_);
    invstdGm_.SetGlobalBuffer((__gm__ T*)invstd + myCStart_ * tileC_ * nLength_, nLength_ * cLength_);
    countGm_.SetGlobalBuffer((__gm__ float*)counts, nLength_);
    runningVarGm_.SetGlobalBuffer((__gm__ T*)runningVar, cLength_);
    meanAllOutGm_.SetGlobalBuffer((__gm__ T*)meanAllOut, cLength_);
    invstdAllOutGm_.SetGlobalBuffer((__gm__ T*)invstdAllOut, cLength_);
    runningVarOutGm_.SetGlobalBuffer((__gm__ T*)runningVarOut, cLength_);
    
    pipe_->InitBuffer(countBuf_, nAlign_ * sizeof(float));
    pipe_->InitBuffer(meanBuf_, nAlign_ * tileC_ * sizeof(T));
    pipe_->InitBuffer(invstdBuf_, nAlign_ * tileC_ * sizeof(T));
    
    if constexpr (!IsSameType<T, float>::value) {
        pipe_->InitBuffer(meanFp32Buf_, nAlign_ * tileC_ * sizeof(float));
        pipe_->InitBuffer(invstdFp32Buf_, nAlign_ * tileC_ * sizeof(float));
    }
    
    pipe_->InitBuffer(runningVarBuf_, tileC_ * sizeof(T));
    if constexpr (!IsSameType<T, float>::value) {
        pipe_->InitBuffer(runningVarFp32Buf_, tileC_ * sizeof(float));
    }
    
    pipe_->InitBuffer(meanAllBuf_, tileC_ * sizeof(float));
    pipe_->InitBuffer(invstdAllBuf_, tileC_ * sizeof(float));
    pipe_->InitBuffer(varSumBuf_, tileC_ * sizeof(float));
    pipe_->InitBuffer(runningVarOutBuf_, tileC_ * sizeof(float));
    pipe_->InitBuffer(tmpBuf_, td_->tmpBufSize);
    pipe_->InitBuffer(onesBuf_, tileC_ * sizeof(float));
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsFusedImpl<T>::Process()
{
    if (myCTiles_ == 0) {
        return;
    }
    
    LocalTensor<float> ones = onesBuf_.Get<float>();
    Duplicate(ones, 1.0f, tileC_);
    
    for (int64_t t = 0; t < myCTiles_; t++) {
        int64_t cStart = (myCStart_ + t) * tileC_;
        int64_t actualTileC = (t == myCTiles_ - 1) ? myCTail_ : tileC_;
        int64_t actualTileCAlign = AlignUp(actualTileC, VL_FP32);
        
        LoadTileCData(cStart, actualTileC);
        
        float countSum = ComputeCountSum();
        
        ComputeMeanAll(actualTileC, countSum);
        ComputeVarSumAndInvstdAll(actualTileC, countSum);
        ComputeRunningVarOut(actualTileC, countSum);
        
        StoreResults(cStart, actualTileC);
    }
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsFusedImpl<T>::LoadTileCData(
    int64_t cStart, int64_t actualTileC)
{
    int64_t actualTileCAlign = AlignUp(actualTileC, VL_FP32);
    
    LocalTensor<float> countLocal = countBuf_.Get<float>();
    DataCopy(countLocal, countGm_, nAlign_);
    
    LocalTensor<T> meanLocal = meanBuf_.Get<T>();
    for (int64_t n = 0; n < nLength_; n++) {
        DataCopy(meanLocal[n * actualTileCAlign], 
                 meanGm_[n * cLength_ + cStart], actualTileCAlign);
    }
    
    LocalTensor<T> invstdLocal = invstdBuf_.Get<T>();
    for (int64_t n = 0; n < nLength_; n++) {
        DataCopy(invstdLocal[n * actualTileCAlign],
                 invstdGm_[n * cLength_ + cStart], actualTileCAlign);
    }
    
    LocalTensor<T> runningVarLocal = runningVarBuf_.Get<T>();
    DataCopy(runningVarLocal, runningVarGm_[cStart], actualTileCAlign);
}

template <typename T>
__aicore__ inline float SyncBatchNormGatherStatsFusedImpl<T>::ComputeCountSum()
{
    LocalTensor<float> countLocal = countBuf_.Get<float>();
    
    float sum = 0.0f;
    for (int64_t n = 0; n < nLength_; n++) {
        sum += countLocal.GetValue(n);
    }
    return sum;
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsFusedImpl<T>::ComputeMeanAll(
    int64_t actualTileC, float countSum)
{
    int64_t actualTileCAlign = AlignUp(actualTileC, VL_FP32);
    
    LocalTensor<T> meanLocal = meanBuf_.Get<T>();
    LocalTensor<float> meanFp32Local = meanFp32Buf_.Get<float>();
    LocalTensor<float> countLocal = countBuf_.Get<float>();
    LocalTensor<float> meanAllLocal = meanAllBuf_.Get<float>();
    LocalTensor<float> tmpLocal = tmpBuf_.Get<float>();
    
    Duplicate(meanAllLocal, 0.0f, actualTileCAlign);
    
    LocalTensor<float> meanData;
    if constexpr (IsSameType<T, float>::value) {
        meanData = meanLocal;
    } else {
        Cast(meanFp32Local, meanLocal, RoundMode::CAST_NONE, nAlign_ * actualTileCAlign);
        meanData = meanFp32Local;
    }
    
    for (int64_t n = 0; n < nLength_; n++) {
        float countN = countLocal.GetValue(n);
        LocalTensor<float> meanRow = meanData[n * actualTileCAlign];
        
        Muls(tmpLocal, meanRow, countN, actualTileC);
        Add(meanAllLocal, meanAllLocal, tmpLocal, actualTileC);
    }
    
    float invCountSum = 1.0f / countSum;
    Muls(meanAllLocal, meanAllLocal, invCountSum, actualTileC);
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsFusedImpl<T>::ComputeVarSumAndInvstdAll(
    int64_t actualTileC, float countSum)
{
    int64_t actualTileCAlign = AlignUp(actualTileC, VL_FP32);
    
    LocalTensor<T> invstdLocal = invstdBuf_.Get<T>();
    LocalTensor<float> invstdFp32Local = invstdFp32Buf_.Get<float>();
    LocalTensor<float> countLocal = countBuf_.Get<float>();
    LocalTensor<float> varSumLocal = varSumBuf_.Get<float>();
    LocalTensor<float> invstdAllLocal = invstdAllBuf_.Get<float>();
    LocalTensor<float> tmpLocal = tmpBuf_.Get<float>();
    LocalTensor<float> onesLocal = onesBuf_.Get<float>();
    
    Duplicate(varSumLocal, 0.0f, actualTileCAlign);
    
    LocalTensor<float> invstdData;
    if constexpr (IsSameType<T, float>::value) {
        invstdData = invstdLocal;
    } else {
        Cast(invstdFp32Local, invstdLocal, RoundMode::CAST_NONE, nAlign_ * actualTileCAlign);
        invstdData = invstdFp32Local;
    }
    
    for (int64_t n = 0; n < nLength_; n++) {
        float countN = countLocal.GetValue(n);
        LocalTensor<float> invstdRow = invstdData[n * actualTileCAlign];
        
        Mul(tmpLocal, invstdRow, invstdRow, actualTileC);
        Div(tmpLocal, onesLocal, tmpLocal, actualTileC);
        Muls(tmpLocal, tmpLocal, countN, actualTileC);
        Add(varSumLocal, varSumLocal, tmpLocal, actualTileC);
    }
    
    Duplicate(invstdAllLocal, countSum, actualTileCAlign);
    
    Adds(tmpLocal, varSumLocal, eps_, actualTileC);
    Div(invstdAllLocal, invstdAllLocal, tmpLocal, actualTileC);
    Sqrt(invstdAllLocal, invstdAllLocal, actualTileC);
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsFusedImpl<T>::ComputeRunningVarOut(
    int64_t actualTileC, float countSum)
{
    LocalTensor<T> runningVarLocal = runningVarBuf_.Get<T>();
    LocalTensor<float> runningVarFp32Local = runningVarFp32Buf_.Get<float>();
    LocalTensor<float> varSumLocal = varSumBuf_.Get<float>();
    LocalTensor<float> runningVarOutLocal = runningVarOutBuf_.Get<float>();
    LocalTensor<float> tmpLocal = tmpBuf_.Get<float>();
    
    LocalTensor<float> runningVarData;
    if constexpr (IsSameType<T, float>::value) {
        runningVarData = runningVarLocal;
    } else {
        Cast(runningVarFp32Local, runningVarLocal, RoundMode::CAST_NONE, AlignUp(actualTileC, VL_FP32));
        runningVarData = runningVarFp32Local;
    }
    
    float oneMinusMomentum = 1.0f - momentum_;
    float invCountSum = 1.0f / countSum;
    
    Muls(tmpLocal, runningVarData, oneMinusMomentum, actualTileC);
    
    LocalTensor<float> tmp2Local = tmpBuf_.Get<float>(AlignUp(actualTileC, VL_FP32));
    Muls(tmp2Local, varSumLocal, invCountSum * momentum_, actualTileC);
    
    Add(runningVarOutLocal, tmpLocal, tmp2Local, actualTileC);
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStatsFusedImpl<T>::StoreResults(
    int64_t cStart, int64_t actualTileC)
{
    int64_t actualTileCAlign = AlignUp(actualTileC, VL_FP32);
    
    LocalTensor<float> meanAllLocal = meanAllBuf_.Get<float>();
    LocalTensor<float> invstdAllLocal = invstdAllBuf_.Get<float>();
    LocalTensor<float> runningVarOutLocal = runningVarOutBuf_.Get<float>();
    
    LocalTensor<T> outTmp;
    
    if constexpr (IsSameType<T, float>::value) {
        DataCopy(meanAllOutGm_[cStart], meanAllLocal, actualTileCAlign);
        DataCopy(invstdAllOutGm_[cStart], invstdAllLocal, actualTileCAlign);
        DataCopy(runningVarOutGm_[cStart], runningVarOutLocal, actualTileCAlign);
    } else {
        LocalTensor<T> castTmp = meanBuf_.Get<T>();
        Cast(castTmp, meanAllLocal, RoundMode::CAST_NONE, actualTileCAlign);
        DataCopy(meanAllOutGm_[cStart], castTmp, actualTileCAlign);
        
        Cast(castTmp, invstdAllLocal, RoundMode::CAST_NONE, actualTileCAlign);
        DataCopy(invstdAllOutGm_[cStart], castTmp, actualTileCAlign);
        
        Cast(castTmp, runningVarOutLocal, RoundMode::CAST_NONE, actualTileCAlign);
        DataCopy(runningVarOutGm_[cStart], castTmp, actualTileCAlign);
    }
}

}

#endif