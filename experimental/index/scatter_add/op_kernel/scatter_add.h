/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SCATTER_ADD_H
#define SCATTER_ADD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "scatter_add_tiling_data.h"
#include "scatter_add_tiling_key.h"

namespace NsScatterAdd {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class ScatterAddKernel {
public:
    __aicore__ inline ScatterAddKernel(){};

    __aicore__ inline void Init(
        GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR var_out, const ScatterAddTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyVarIn();
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> indicesQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> updatesQueue;
    TQue<QuePosition::VECOUT, 1> tmpQueue;

    GlobalTensor<int32_t> indicesGM;
    GlobalTensor<T> updatesGM;
    GlobalTensor<T> varGM;
    GlobalTensor<T> varOutGM;

    int64_t blockLength_ = 0;
    int64_t tileLength_ = 0;
    int64_t varLength_ = 0;
    int64_t totalLength_ = 0;
};

template <typename T>
__aicore__ inline void ScatterAddKernel<T>::Init(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR var_out, const ScatterAddTilingData* tilingData)
{
    blockLength_ = tilingData->blockLength;
    tileLength_ = tilingData->ubTileLength;
    varLength_ = tilingData->varLength;
    totalLength_ = tilingData->totalLength;

    int32_t blockIdx = AscendC::GetBlockIdx();
    int32_t blockNum = AscendC::GetBlockNum();

    int64_t startIdx = blockIdx * tilingData->blockLength;
    int64_t remainLength = totalLength_ - startIdx;
    int64_t actualBlockLength = (remainLength > tilingData->blockLength) ? tilingData->blockLength : remainLength;

    varGM.SetGlobalBuffer((__gm__ T*)var, varLength_);
    varOutGM.SetGlobalBuffer((__gm__ T*)var_out, varLength_);
    indicesGM.SetGlobalBuffer((__gm__ int32_t*)indices + startIdx, actualBlockLength);
    updatesGM.SetGlobalBuffer((__gm__ T*)updates + startIdx, actualBlockLength);

    int64_t copySize = (varLength_ * sizeof(T) + 32 - 1) / 32 * 32;
    pipe.InitBuffer(tmpQueue, 1, copySize);
    pipe.InitBuffer(indicesQueue, BUFFER_NUM, tileLength_ * sizeof(int32_t));
    pipe.InitBuffer(updatesQueue, BUFFER_NUM, tileLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void ScatterAddKernel<T>::CopyVarIn()
{
    int64_t totalElements = varLength_;
    int64_t elementsPerBlock = (totalElements + AscendC::GetBlockNum() - 1) / AscendC::GetBlockNum();
    int64_t startIdx = AscendC::GetBlockIdx() * elementsPerBlock;
    int64_t endIdx = (startIdx + elementsPerBlock > totalElements) ? totalElements : startIdx + elementsPerBlock;
    int64_t copyLength = endIdx - startIdx;

    if (copyLength > 0) {
        LocalTensor<T> tmp = tmpQueue.AllocTensor<T>();
        DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = copyLength * sizeof(T);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        AscendC::DataCopy(tmp, varGM[startIdx], copyParams);
        AscendC::DataCopy(varOutGM[startIdx], tmp, copyParams);
        tmpQueue.FreeTensor(tmp);
    }
}

template <typename T>
__aicore__ inline void ScatterAddKernel<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<int32_t> indicesLocal = indicesQueue.AllocTensor<int32_t>();
    LocalTensor<T> updatesLocal = updatesQueue.AllocTensor<T>();

    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(int32_t);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    AscendC::DataCopyPad(indicesLocal, indicesGM[progress * tileLength_], copyParams, {false, 0, 0, 0});

    copyParams.blockLen = currentNum * sizeof(T);
    AscendC::DataCopyPad(updatesLocal, updatesGM[progress * tileLength_], copyParams, {false, 0, 0, 0});

    indicesQueue.EnQue(indicesLocal);
    updatesQueue.EnQue(updatesLocal);
}

template <typename T>
__aicore__ inline void ScatterAddKernel<T>::Compute(int64_t currentNum)
{
    LocalTensor<int32_t> indicesLocal = indicesQueue.DeQue<int32_t>();
    LocalTensor<T> updatesLocal = updatesQueue.DeQue<T>();

    AscendC::SetAtomicAdd<T>();

    for (int64_t i = 0; i < currentNum; i++) {
        int32_t idx = indicesLocal.GetValue(i);
        if (idx >= 0 && idx < varLength_) {
            T varVal = varOutGM.GetValue(idx);
            T updateVal = updatesLocal.GetValue(i);
            varOutGM.SetValue(idx, varVal + updateVal);
        }
    }

    indicesQueue.FreeTensor(indicesLocal);
    updatesQueue.FreeTensor(updatesLocal);
}

template <typename T>
__aicore__ inline void ScatterAddKernel<T>::Process()
{
    CopyVarIn();

    int64_t loopCount = (blockLength_ + tileLength_ - 1) / tileLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - tileLength_ * i) : tileLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
    }
}

} // namespace NsScatterAdd
#endif
