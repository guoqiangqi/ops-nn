/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "arch35/softplus_grad.h"

using namespace AscendC;

template <typename T>
__aicore__ inline void KernelSoftplusGrad<T>::Init(TPipe* pipeIn, GM_ADDR gradOutput, GM_ADDR inputFeatures, GM_ADDR gradInput,
                                                    GM_ADDR workspace, const SoftplusGradTilingData& tilingData) {
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");

    this->pipe = pipeIn;
    uint32_t coreIdx = GetBlockIdx();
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

    // 全局偏移量（使用 int64_t 避免大张量溢出）
    int64_t globalOffset = 0;
    if (coreIdx < tilingData.tailBlockNum) {
        globalOffset = static_cast<int64_t>(coreIdx) * tilingData.actualBigCoreDataNum;
    } else {
        globalOffset = static_cast<int64_t>(tilingData.tailBlockNum) * tilingData.actualBigCoreDataNum +
                       static_cast<int64_t>(coreIdx - tilingData.tailBlockNum) * tilingData.actualSmallCoreDataNum;
    }

    // 绑定全局缓冲区
    auto gradOutputT = reinterpret_cast<__gm__ T*>(gradOutput);
    auto inputFeaturesT = reinterpret_cast<__gm__ T*>(inputFeatures);
    auto gradInputT = reinterpret_cast<__gm__ T*>(gradInput);

    gradOutputGm.SetGlobalBuffer(gradOutputT + globalOffset, this->actualCoreDataNum);
    inputFeaturesGm.SetGlobalBuffer(inputFeaturesT + globalOffset, this->actualCoreDataNum);
    gradInputGm.SetGlobalBuffer(gradInputT + globalOffset, this->actualCoreDataNum);

    // 使用512字节对齐（DataCopy）和256字节对齐（计算）
    uint32_t dataCopyAlignment = 512;  // DataCopy改为512字节对齐
    uint32_t computeAlignment = 256;

    // 由于host侧已处理对齐，kernel侧直接使用对齐后的长度
    uint32_t bufferSizeCompute = this->processDataNum_computes * sizeof(float);
    uint32_t bufferSizeCopy = this->tileDataNum * typeLength;

    // 确保缓冲区大小满足对齐要求
    bufferSizeCompute = (bufferSizeCompute + computeAlignment - 1) / computeAlignment * computeAlignment;
    bufferSizeCopy = (bufferSizeCopy + dataCopyAlignment - 1) / dataCopyAlignment * dataCopyAlignment;

    // 初始化缓冲区
    pipe->InitBuffer(gradOutputQueue, BUFFER_NUM, bufferSizeCopy);
    pipe->InitBuffer(inputFeaturesQueue, BUFFER_NUM, bufferSizeCopy);
    pipe->InitBuffer(gradInputQueue, BUFFER_NUM, bufferSizeCopy);

    // 3 --> 申请3个连续长度为bufferSizeCompute 缓冲区
    pipe->InitBuffer(mainComputeBuf, bufferSizeCompute * 3);
    pipe->InitBuffer(intermediateBuf, bufferSizeCompute);
    // mask 使用 uint8_t，每个元素占 1 字节，bufferSizeCompute/4 可容纳足够 mask 元素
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

    LocalTensor<T> gradOutputLocal = gradOutputQueue.AllocTensor<T>();
    LocalTensor<T> inputFeaturesLocal = inputFeaturesQueue.AllocTensor<T>();
    
    // Use DataCopyPad when copy length is less than compute length (non-aligned tail)
    if (copyLength < static_cast<uint32_t>(this->currentProcessDataNumComputes)) {
        AscendC::DataCopyExtParams dataCopyExtParams;
        AscendC::DataCopyPadExtParams<T> dataCopyPadExtParams;
        dataCopyExtParams.blockCount = 1;
        // Align blockLen to 32 bytes for Ascend 950 hardware requirement
        uint32_t blockLenBytes = copyLength * sizeof(T);
        dataCopyExtParams.blockLen = ((blockLenBytes + 31) / 32) * 32;
        AscendC::DataCopyPad(gradOutputLocal, gradOutputGm[offset], dataCopyExtParams, dataCopyPadExtParams);
        AscendC::DataCopyPad(inputFeaturesLocal, inputFeaturesGm[offset], dataCopyExtParams, dataCopyPadExtParams);
    } else {
        DataCopy(gradOutputLocal, gradOutputGm[offset], copyLength);
        DataCopy(inputFeaturesLocal, inputFeaturesGm[offset], copyLength);
    }
    
    gradOutputQueue.EnQue(gradOutputLocal);
    inputFeaturesQueue.EnQue(inputFeaturesLocal);
}

template <typename T>
__aicore__ inline void KernelSoftplusGrad<T>::CopyOut(int32_t progress) {
    uint32_t copyLength = static_cast<uint32_t>(this->processDataNum);
    uint32_t offset = progress * static_cast<uint32_t>(this->tileDataNum);

    LocalTensor<T> yLocal = gradInputQueue.DeQue<T>();
    
    // Use DataCopyPad when copy length is less than compute length (non-aligned tail)
    if (copyLength < static_cast<uint32_t>(this->currentProcessDataNumComputes)) {
        AscendC::DataCopyExtParams dataCopyExtParams;
        dataCopyExtParams.blockCount = 1;
        // Align blockLen to 32 bytes for Ascend 950 hardware requirement
        uint32_t blockLenBytes = copyLength * sizeof(T);
        dataCopyExtParams.blockLen = ((blockLenBytes + 31) / 32) * 32;
        AscendC::DataCopyPad(gradInputGm[offset], yLocal, dataCopyExtParams);
    } else {
        DataCopy(gradInputGm[offset], yLocal, copyLength);
    }
    
    gradInputQueue.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void KernelSoftplusGrad<T>::Compute(int32_t progress) {
    const float one_val = 1.0f;
    const float neg_one = -1.0f;

    // 使用实际计算长度，host侧已确保对齐
    uint32_t computeLength = this->currentProcessDataNumComputes;

    LocalTensor<float> mainCompute = mainComputeBuf.Get<float>();
    LocalTensor<float> intermediate = intermediateBuf.Get<float>();
    LocalTensor<uint8_t> linearMask = maskBuf.Get<uint8_t>();
    LocalTensor<float> temp1 = tempBuf1.Get<float>();
    LocalTensor<float> temp2 = tempBuf2.Get<float>();

    uint32_t tensorSize = this->currentProcessDataNumComputes;
    LocalTensor<float> gradOutputFloat = mainCompute;
    LocalTensor<float> inputFeaturesFloat = mainCompute[tensorSize];
    LocalTensor<float> gradInputFloat = mainCompute[tensorSize * 2];

    // 数据类型转换
    LocalTensor<T> gradOutputLocal = gradOutputQueue.DeQue<T>();
    LocalTensor<T> inputFeaturesLocal = inputFeaturesQueue.DeQue<T>();

    // 根据模板类型进行不同的转换处理
    // 对于非对齐的 tail，使用 computeLength 以确保复制所有填充的数据
    uint32_t castLength = (static_cast<uint32_t>(this->processDataNum) < computeLength) 
                          ? computeLength 
                          : static_cast<uint32_t>(this->processDataNum);
    
    if constexpr (std::is_same_v<T, float>) {
        DataCopy(gradOutputFloat, gradOutputLocal, castLength);
        DataCopy(inputFeaturesFloat, inputFeaturesLocal, castLength);
    } else {
        Cast(gradOutputFloat, gradOutputLocal, RoundMode::CAST_NONE, castLength);
        Cast(inputFeaturesFloat, inputFeaturesLocal, RoundMode::CAST_NONE, castLength);
    }

    gradOutputQueue.FreeTensor(gradOutputLocal);
    inputFeaturesQueue.FreeTensor(inputFeaturesLocal);

    // NumericalStable piecewise sigmoid:
    //   x >= 0: sigmoid(x) = 1 / (1 + exp(-x))
    //   x <  0: sigmoid(x) = exp(x) / (1 + exp(x))
    //
    // Register usage: intermediate, linearMask, temp1, temp2
    // Strategy: compute both branches, Select based on mask

    // Step 1: mask = (x >= 0)
    const float zero_val = 0.0f;
    CompareScalar(linearMask, inputFeaturesFloat, zero_val, CMPMODE::GE, computeLength);

    // Step 2: pos branch: 1 / (1 + exp(-x))
    Muls(temp1, inputFeaturesFloat, neg_one, computeLength);  // temp1 = -x
    Exp(temp2, temp1, computeLength);  // temp2 = exp(-x)
    Adds(temp2, temp2, one_val, computeLength);  // temp2 = 1 + exp(-x)
    Duplicate(temp1, one_val, computeLength);  // temp1 = 1.0
    Div(intermediate, temp1, temp2, computeLength);  // intermediate = 1/(1+exp(-x))

    // Step 3: neg branch: exp(x) / (1 + exp(x))
    Exp(temp1, inputFeaturesFloat, computeLength);  // temp1 = exp(x)
    Adds(temp2, temp1, one_val, computeLength);  // temp2 = 1 + exp(x)
    Div(temp1, temp1, temp2, computeLength);  // temp1 = exp(x)/(1+exp(x))

    // Step 4: select: mask=1 (x>=0) → intermediate, mask=0 (x<0) → temp1
    Select(intermediate, linearMask, intermediate, temp1, SELMODE::VSEL_TENSOR_TENSOR_MODE, computeLength);

    // backprops = gradients * sigmoid(features)
    Mul(gradInputFloat, gradOutputFloat, intermediate, computeLength);

    // 结果类型转换
    LocalTensor<T> outputLocal = gradInputQueue.AllocTensor<T>();

    if constexpr (std::is_same_v<T, float>) {
        DataCopy(outputLocal, gradInputFloat, castLength);
    } else {
        Cast(outputLocal, gradInputFloat, RoundMode::CAST_ROUND, castLength);
    }

    gradInputQueue.EnQue(outputLocal);
}

// 模板 kernel 函数（内部实现）
template <typename T>
__aicore__ inline void softplus_grad_kernel(GM_ADDR gradOutput, GM_ADDR inputFeatures, GM_ADDR gradInput,
                                            GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(SoftplusGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(SoftplusGradTilingData, tilingData, tiling);

    TPipe pipe;

    KernelSoftplusGrad<T> op;
    op.Init(&pipe, gradOutput, inputFeatures, gradInput, workspace, tilingData);
    op.Process();
}

extern "C" __global__ __aicore__ void softplus_grad(GM_ADDR gradients, GM_ADDR features, GM_ADDR backprops,
                                                    GM_ADDR workspace, GM_ADDR tiling) {
    #ifndef DTYPE_GRADIENTS
        #define DTYPE_GRADIENTS half
    #endif
    
    softplus_grad_kernel<DTYPE_GRADIENTS>(gradients, features, backprops, workspace, tiling);
}