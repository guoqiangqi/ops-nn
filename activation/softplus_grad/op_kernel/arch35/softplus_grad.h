/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SOFTPLUS_GRAD_KERNEL_H
#define SOFTPLUS_GRAD_KERNEL_H

#include "kernel_operator.h"
#include "softplus_grad_tiling_data.h"

constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t BLOCK_SIZE = 512;

template <typename T>
class KernelSoftplusGrad {
   public:
    __aicore__ inline KernelSoftplusGrad() {}
    __aicore__ inline void Init(AscendC::TPipe* pipeIn, GM_ADDR gradOutput, GM_ADDR inputFeatures, GM_ADDR gradInput,
                                GM_ADDR workspace, const SoftplusGradTilingData& tilingData);
    __aicore__ inline void Process();

   private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);

   private:
    AscendC::TPipe* pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> gradOutputQueue;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inputFeaturesQueue;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> gradInputQueue;

    AscendC::TBuf<AscendC::QuePosition::VECCALC> mainComputeBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> intermediateBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> maskBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tempBuf1;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tempBuf2;

    AscendC::GlobalTensor<T> gradOutputGm;
    AscendC::GlobalTensor<T> inputFeaturesGm;
    AscendC::GlobalTensor<T> gradInputGm;

    uint64_t typeLength;
    uint64_t coreDataNum;
    uint64_t actualCoreDataNum;
    uint64_t tileNum;
    uint64_t tileDataNum;
    uint64_t tailDataNum;
    uint64_t processDataNum;
    uint64_t processDataNum_computes;
    uint64_t tailprocessDataNum_computes;
    uint64_t currentProcessDataNumComputes;
    uint64_t isSmallShape;
};

template <typename T>
__aicore__ inline void KernelSoftplusGrad<T>::Init(AscendC::TPipe* pipeIn, GM_ADDR gradOutput, GM_ADDR inputFeatures,
                                                    GM_ADDR gradInput, GM_ADDR workspace,
                                                    const SoftplusGradTilingData& tilingData) {
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");

    this->pipe = pipeIn;
    uint32_t coreIdx = AscendC::GetBlockIdx();
    this->typeLength = tilingData.typeLength;

    if (coreIdx < tilingData.tailBlockNum) {
        this->coreDataNum = tilingData.bigCoreDataNum;
        this->actualCoreDataNum = tilingData.actualBigCoreDataNum;
        this->tileNum = tilingData.finalBigTileNum;
        this->tailDataNum = tilingData.bigTailDataNum;
        this->processDataNum_computes = tilingData.bigprocessDataNum_computes;
        this->tailprocessDataNum_computes = tilingData.tailbigprocessDataNum_computes;
    } else {
        this->coreDataNum = tilingData.smallCoreDataNum;
        this->actualCoreDataNum = tilingData.actualSmallCoreDataNum;
        this->tileNum = tilingData.finalSmallTileNum;
        this->tailDataNum = tilingData.smallTailDataNum;
        this->processDataNum_computes = tilingData.smallprocessDataNum_computes;
        this->tailprocessDataNum_computes = tilingData.tailsmallprocessDataNum_computes;
    }
    this->tileDataNum = tilingData.tileDataNum;
    this->isSmallShape = tilingData.isSmallShape;

    int64_t globalOffset = 0;
    if (coreIdx < tilingData.tailBlockNum) {
        globalOffset = static_cast<int64_t>(coreIdx) * tilingData.actualBigCoreDataNum;
    } else {
        globalOffset = static_cast<int64_t>(tilingData.tailBlockNum) * tilingData.actualBigCoreDataNum +
                       static_cast<int64_t>(coreIdx - tilingData.tailBlockNum) * tilingData.actualSmallCoreDataNum;
    }

    auto gradOutputT = reinterpret_cast<__gm__ T*>(gradOutput);
    auto inputFeaturesT = reinterpret_cast<__gm__ T*>(inputFeatures);
    auto gradInputT = reinterpret_cast<__gm__ T*>(gradInput);

    gradOutputGm.SetGlobalBuffer(gradOutputT + globalOffset, this->actualCoreDataNum);
    inputFeaturesGm.SetGlobalBuffer(inputFeaturesT + globalOffset, this->actualCoreDataNum);
    gradInputGm.SetGlobalBuffer(gradInputT + globalOffset, this->actualCoreDataNum);

    uint32_t dataCopyAlignment = 512;
    uint32_t computeAlignment = 256;

    uint32_t bufferSizeCompute = this->processDataNum_computes * sizeof(float);
    uint32_t bufferSizeCopy = this->tileDataNum * typeLength;

    bufferSizeCompute = (bufferSizeCompute + computeAlignment - 1) / computeAlignment * computeAlignment;
    bufferSizeCopy = (bufferSizeCopy + dataCopyAlignment - 1) / dataCopyAlignment * dataCopyAlignment;

    pipe->InitBuffer(gradOutputQueue, BUFFER_NUM, bufferSizeCopy);
    pipe->InitBuffer(inputFeaturesQueue, BUFFER_NUM, bufferSizeCopy);
    pipe->InitBuffer(gradInputQueue, BUFFER_NUM, bufferSizeCopy);

    pipe->InitBuffer(mainComputeBuf, bufferSizeCompute * 3);
    pipe->InitBuffer(intermediateBuf, bufferSizeCompute);
    pipe->InitBuffer(maskBuf, bufferSizeCompute / 4);
    pipe->InitBuffer(tempBuf1, bufferSizeCompute);
    pipe->InitBuffer(tempBuf2, bufferSizeCompute);
}

template <typename T>
__aicore__ inline void KernelSoftplusGrad<T>::Process() {
    int32_t loopCount = this->tileNum;
    for (int32_t i = 0; i < loopCount - 1; i++) {
        this->processDataNum = this->tileDataNum;
        this->currentProcessDataNumComputes = this->processDataNum_computes;
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
    this->processDataNum = this->tailDataNum;
    this->currentProcessDataNumComputes = this->tailprocessDataNum_computes;
    CopyIn(loopCount - 1);
    Compute(loopCount - 1);
    CopyOut(loopCount - 1);
}

template <typename T>
__aicore__ inline void KernelSoftplusGrad<T>::CopyIn(int32_t progress) {
    uint32_t copyLength = static_cast<uint32_t>(this->processDataNum);
    uint32_t offset = progress * static_cast<uint32_t>(this->tileDataNum);

    AscendC::LocalTensor<T> gradOutputLocal = gradOutputQueue.AllocTensor<T>();
    AscendC::LocalTensor<T> inputFeaturesLocal = inputFeaturesQueue.AllocTensor<T>();

    if (copyLength < static_cast<uint32_t>(this->currentProcessDataNumComputes)) {
        AscendC::DataCopyExtParams dataCopyExtParams;
        AscendC::DataCopyPadExtParams<T> dataCopyPadExtParams;
        dataCopyExtParams.blockCount = 1;
        uint32_t blockLenBytes = copyLength * sizeof(T);
        dataCopyExtParams.blockLen = ((blockLenBytes + 31) / 32) * 32;
        AscendC::DataCopyPad(gradOutputLocal, gradOutputGm[offset], dataCopyExtParams, dataCopyPadExtParams);
        AscendC::DataCopyPad(inputFeaturesLocal, inputFeaturesGm[offset], dataCopyExtParams, dataCopyPadExtParams);
    } else {
        AscendC::DataCopy(gradOutputLocal, gradOutputGm[offset], copyLength);
        AscendC::DataCopy(inputFeaturesLocal, inputFeaturesGm[offset], copyLength);
    }

    gradOutputQueue.EnQue(gradOutputLocal);
    inputFeaturesQueue.EnQue(inputFeaturesLocal);
}

template <typename T>
__aicore__ inline void KernelSoftplusGrad<T>::CopyOut(int32_t progress) {
    uint32_t copyLength = static_cast<uint32_t>(this->processDataNum);
    uint32_t offset = progress * static_cast<uint32_t>(this->tileDataNum);

    AscendC::LocalTensor<T> yLocal = gradInputQueue.DeQue<T>();

    if (copyLength < static_cast<uint32_t>(this->currentProcessDataNumComputes)) {
        AscendC::DataCopyExtParams dataCopyExtParams;
        dataCopyExtParams.blockCount = 1;
        uint32_t blockLenBytes = copyLength * sizeof(T);
        dataCopyExtParams.blockLen = ((blockLenBytes + 31) / 32) * 32;
        AscendC::DataCopyPad(gradInputGm[offset], yLocal, dataCopyExtParams);
    } else {
        AscendC::DataCopy(gradInputGm[offset], yLocal, copyLength);
    }

    gradInputQueue.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void KernelSoftplusGrad<T>::Compute(int32_t progress) {
    const float one_val = 1.0f;
    const float neg_one = -1.0f;

    uint32_t computeLength = this->currentProcessDataNumComputes;

    AscendC::LocalTensor<float> mainCompute = mainComputeBuf.Get<float>();
    AscendC::LocalTensor<float> intermediate = intermediateBuf.Get<float>();
    AscendC::LocalTensor<uint8_t> linearMask = maskBuf.Get<uint8_t>();
    AscendC::LocalTensor<float> temp1 = tempBuf1.Get<float>();
    AscendC::LocalTensor<float> temp2 = tempBuf2.Get<float>();

    uint32_t tensorSize = this->currentProcessDataNumComputes;
    AscendC::LocalTensor<float> gradOutputFloat = mainCompute;
    AscendC::LocalTensor<float> inputFeaturesFloat = mainCompute[tensorSize];
    AscendC::LocalTensor<float> gradInputFloat = mainCompute[tensorSize * 2];

    AscendC::LocalTensor<T> gradOutputLocal = gradOutputQueue.DeQue<T>();
    AscendC::LocalTensor<T> inputFeaturesLocal = inputFeaturesQueue.DeQue<T>();

    uint32_t castLength = (static_cast<uint32_t>(this->processDataNum) < computeLength)
                          ? computeLength
                          : static_cast<uint32_t>(this->processDataNum);

    if constexpr (std::is_same_v<T, float>) {
        AscendC::DataCopy(gradOutputFloat, gradOutputLocal, castLength);
        AscendC::DataCopy(inputFeaturesFloat, inputFeaturesLocal, castLength);
    } else {
        AscendC::Cast(gradOutputFloat, gradOutputLocal, AscendC::RoundMode::CAST_NONE, castLength);
        AscendC::Cast(inputFeaturesFloat, inputFeaturesLocal, AscendC::RoundMode::CAST_NONE, castLength);
    }

    gradOutputQueue.FreeTensor(gradOutputLocal);
    inputFeaturesQueue.FreeTensor(inputFeaturesLocal);

    const float zero_val = 0.0f;
    AscendC::CompareScalar(linearMask, inputFeaturesFloat, zero_val, AscendC::CMPMODE::GE, computeLength);

    AscendC::Muls(temp1, inputFeaturesFloat, neg_one, computeLength);
    AscendC::Exp(temp2, temp1, computeLength);
    AscendC::Adds(temp2, temp2, one_val, computeLength);
    AscendC::Duplicate(temp1, one_val, computeLength);
    AscendC::Div(intermediate, temp1, temp2, computeLength);

    AscendC::Exp(temp1, inputFeaturesFloat, computeLength);
    AscendC::Adds(temp2, temp1, one_val, computeLength);
    AscendC::Div(temp1, temp1, temp2, computeLength);

    AscendC::Select(intermediate, linearMask, intermediate, temp1, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, computeLength);

    AscendC::Mul(gradInputFloat, gradOutputFloat, intermediate, computeLength);

    AscendC::LocalTensor<T> outputLocal = gradInputQueue.AllocTensor<T>();

    if constexpr (std::is_same_v<T, float>) {
        AscendC::DataCopy(outputLocal, gradInputFloat, castLength);
    } else {
        AscendC::Cast(outputLocal, gradInputFloat, AscendC::RoundMode::CAST_ROUND, castLength);
    }

    gradInputQueue.EnQue(outputLocal);
}

extern "C" __global__ __aicore__ void softplus_grad(GM_ADDR gradOutput, GM_ADDR inputFeatures, GM_ADDR gradInput,
                                                   GM_ADDR workspace, GM_ADDR tiling);

#endif  // SOFTPLUS_GRAD_KERNEL_H
