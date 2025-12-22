/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Shi Xiangyang <@shi-xiangyang225>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file sync_bn_training_update.h
 * \brief
 */
#ifndef __SYNC_BN_TRAINING_UPDATE_H__
#define __SYNC_BN_TRAINING_UPDATE_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sync_bn_training_update_tiling_data.h"
#include "sync_bn_training_update_tiling_key.h"

namespace NsSyncBnTrainingUpdate {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t DATA_CACHE_CLEAN_NEED = 64;
constexpr int32_t SLOT = DATA_CACHE_CLEAN_NEED / sizeof(float); // 每个slot占用的float数
constexpr bool isReuse = false;

template <typename T>
class SyncBnTrainingUpdate {
public:
    __aicore__ inline SyncBnTrainingUpdate(){};

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y1, GM_ADDR y2, GM_ADDR workspace, SyncBnTrainingUpdateTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Reduce(int32_t progress);
    __aicore__ inline void Normalization(int32_t progress);
    __aicore__ inline void SumAndSyncAll();

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX1;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY1;
    TBuf<QuePosition::VECCALC> gmBuffer;
    TBuf<QuePosition::VECCALC> localBuffer;
    TBuf<QuePosition::VECCALC> tmp_u;
    TBuf<QuePosition::VECCALC> tmp_var;
    TBuf<QuePosition::VECCALC> LocalBuffer;
    TBuf<QuePosition::VECCALC> tmp;

    GlobalTensor<T> x1Gm;
    GlobalTensor<T> x2Gm;
    GlobalTensor<T> y1Gm;
    GlobalTensor<T> y2Gm;
    GlobalTensor<T> workGm;

    uint32_t coreDataNum;
    uint32_t tileNum;
    uint32_t tileDataNum;
    uint32_t tailDataNum;
    uint32_t processDataNum;

    uint32_t inputNum;
    float momentum;

    LocalTensor<T> localSum;
};

template <typename T>
__aicore__ inline void SyncBnTrainingUpdate<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y1, GM_ADDR y2, GM_ADDR workspace, SyncBnTrainingUpdateTilingData* tilingData)
{
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
    uint32_t coreNum = GetBlockIdx();
    uint32_t globalBufferIndex = tilingData->bigCoreDataNum * GetBlockIdx();
    this->tileDataNum = tilingData->tileDataNum;
    this->inputNum = tilingData->inputNum;
    this->momentum = tilingData->momentum;
    if (coreNum < tilingData->tailBlockNum) {
        this->coreDataNum = tilingData->bigCoreDataNum;
        this->tileNum = tilingData->finalBigTileNum;
        this->tailDataNum = tilingData->bigTailDataNum;
    }
    else {
        this->coreDataNum = tilingData->smallCoreDataNum;
        this->tileNum = tilingData->finalSmallTileNum;
        this->tailDataNum = tilingData->smallTailDataNum;
        globalBufferIndex -= (tilingData->bigCoreDataNum - tilingData->smallCoreDataNum) * (GetBlockIdx() - tilingData->tailBlockNum);
    }
    x1Gm.SetGlobalBuffer((__gm__ T*)x1 + globalBufferIndex, this->coreDataNum);
    y1Gm.SetGlobalBuffer((__gm__ T*)y1 + globalBufferIndex, this->coreDataNum);
    x2Gm.SetGlobalBuffer((__gm__ T*)x2, 2 * sizeof(T));// running_mean & running_var
    y2Gm.SetGlobalBuffer((__gm__ T*)y2, 2 * sizeof(T)); 
    workGm.SetGlobalBuffer((__gm__ T*)workspace, DATA_CACHE_CLEAN_NEED / sizeof(T)); // 64 bytes 对齐
    pipe.InitBuffer(inQueueX1, BUFFER_NUM, this->tileDataNum * sizeof(T));
    pipe.InitBuffer(outQueueY1, BUFFER_NUM, this->tileDataNum * sizeof(T));
    pipe.InitBuffer(gmBuffer, SLOT * sizeof(float));
    pipe.InitBuffer(tmp_u, this->tileDataNum * sizeof(float));
    pipe.InitBuffer(tmp_var, this->tileDataNum * sizeof(float));
    pipe.InitBuffer(tmp, SLOT * sizeof(float));
    pipe.InitBuffer(LocalBuffer, 2 * sizeof(float));
    this->localSum = LocalBuffer.Get<float>();
    Duplicate(localSum,static_cast<float>(0), 2);
}

template <typename T>
__aicore__ inline void SyncBnTrainingUpdate<T>::CopyIn(int32_t progress)
{
    LocalTensor<T> x1Local = inQueueX1.AllocTensor<T>();
    DataCopy(x1Local, x1Gm[progress * this->tileDataNum], this->processDataNum);
    inQueueX1.EnQue(x1Local);
}

template <typename T>
__aicore__ inline void SyncBnTrainingUpdate<T>::CopyOut(int32_t progress)
{
    LocalTensor<T> y1Local = outQueueY1.DeQue<T>();
    DataCopy(y1Gm[progress * this->tileDataNum], y1Local, this->processDataNum);
    outQueueY1.FreeTensor(y1Local);
}

template <typename T>
__aicore__ inline void SyncBnTrainingUpdate<T>::Reduce(int32_t progress)
{
    LocalTensor<T> tileLocal = inQueueX1.DeQue<T>();
    LocalTensor<float> tmpLocal = tmp.Get<float>();
    Duplicate(tmpLocal, static_cast<float>(0), 1);
    const uint32_t shape[] = { 1, this->processDataNum};//只支持二维数组
    ReduceSum<float, Pattern::Reduce::AR, isReuse>(tmpLocal, tileLocal, shape, true);
    float mean = tmpLocal.GetValue(0);

    float exponent = 2.0f;  // 标量指数：与 T（float）类型一致
    Power(tileLocal, tileLocal, exponent, this->processDataNum); 
    Duplicate(tmpLocal, static_cast<float>(0), 1);
    ReduceSum<float, Pattern::Reduce::AR, isReuse>(tmpLocal, tileLocal, shape, true);
    float var = tmpLocal.GetValue(0);

    this->localSum.SetValue(0,this->localSum.GetValue(0) + mean);
    this->localSum.SetValue(1,this->localSum.GetValue(1) + var);
    inQueueX1.FreeTensor(tileLocal);
}

template <typename T>
__aicore__ inline void SyncBnTrainingUpdate<T>::Normalization(int32_t progress)
{
    LocalTensor<T> tileLocal = inQueueX1.DeQue<T>();
    LocalTensor<T> tileOut = outQueueY1.AllocTensor<T>();

    LocalTensor<float> uTensor = tmp_u.Get<float>();
    LocalTensor<float> varTensor = tmp_var.Get<float>();
    Duplicate(uTensor, workGm.GetValue(0), this->processDataNum);
    Duplicate(varTensor, workGm.GetValue(1), this->processDataNum);

    Sub(tileLocal, tileLocal, uTensor, this->processDataNum);
    Adds(varTensor, varTensor, (float)1e-8, this->processDataNum);
    Sqrt(varTensor, varTensor, this->processDataNum);
    Div(tileOut, tileLocal, varTensor, this->processDataNum);

    outQueueY1.EnQue(tileOut);
    inQueueX1.FreeTensor(tileLocal);
}

template <typename T>
__aicore__ inline void SyncBnTrainingUpdate<T>::SumAndSyncAll()
{
    LocalTensor<float> tmpBuf = gmBuffer.Get<float>();
    Duplicate(tmpBuf, 0.0f, 8);           // 清零

    tmpBuf.SetValue(0, this->localSum.GetValue(0));
    tmpBuf.SetValue(1, this->localSum.GetValue(1));

    SetAtomicAdd<float>();
    DataCopy(workGm[0], tmpBuf, 8);       // 搬 8 个 float (32B 对齐)
    SetAtomicNone();
    
    DataCacheCleanAndInvalid<float, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(workGm[0]);
    SyncAll();

    // 所有核等待原子操作完成（关键！用PipeBarrier();同步）
     PipeBarrier<PIPE_V>();

    if (GetBlockIdx() == 0) {//核0计算全局均值和方差
        float u =  workGm.GetValue(0) / this->inputNum;
        float var = workGm.GetValue(1) / this->inputNum - u * u;//全局方差，如需无偏方差将 this->inputNum调整为 this->inputNum - 1

        workGm.SetValue(0, u);
        workGm.SetValue(1, var);

        DataCacheCleanAndInvalid<float, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(workGm[0]);
    }
    PipeBarrier<PIPE_V>();
    SyncAll();
}

template <typename T>
__aicore__ inline void SyncBnTrainingUpdate<T>::Process()
{   
    int32_t loopCount = this->tileNum;
    this->processDataNum = this->tileDataNum;
    for (int32_t i = 0; i < loopCount-1; i++) {
        CopyIn(i);
        Reduce(i);
    }
    this->processDataNum = this->tailDataNum;
    CopyIn(loopCount-1);
    Reduce(loopCount-1);

    SumAndSyncAll();

    this->processDataNum = this->tileDataNum;
    for (int32_t i = 0; i < loopCount-1; i++) {
        CopyIn(i);
        Normalization(i);
        CopyOut(i);
    }
    this->processDataNum = this->tailDataNum;
    CopyIn(loopCount-1);
    Normalization(loopCount-1);
    CopyOut(loopCount-1);

    if (GetBlockIdx() == 0) {
            float new_running_mean = this->momentum * x2Gm.GetValue(0) + (1 - this->momentum) * workGm.GetValue(0);
            float new_running_var = this->momentum * x2Gm.GetValue(1) + (1 - this->momentum) * workGm.GetValue(1);
            y2Gm.SetValue(0, new_running_mean);
            y2Gm.SetValue(1, new_running_var);
            // 确保y2写回GM缓存（必须！）
            AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(y2Gm[0]);
        }
}

} // namespace NsSyncBnTrainingUpdate
#endif // SYNC_BN_TRAINING_UPDATE_H