/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
*/

#include "softplus_v2_grad.h"

// 移除kernel侧的对齐函数，因为host侧已处理

__aicore__ inline void KernelSoftplusV2Grad::Init(TPipe* pipeIn, GM_ADDR gradOutput, GM_ADDR self, GM_ADDR gradInput, GM_ADDR workspace,
                                                   const SoftplusV2GradTilingData& tilingData) {
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
    
    this->pipe = pipeIn;
    uint32_t coreIdx = GetBlockIdx();
    this->betaVal = tilingData.beta;
    this->thresholdVal = tilingData.threshold;
    this->dataType = tilingData.dataType;
    this->typeLength = tilingData.typeLength;

    // 核心数据分配
    if (coreIdx < tilingData.tailBlockNum) {
        this->coreDataNum = tilingData.bigCoreDataNum;
        this->tileNum = tilingData.finalBigTileNum;
        this->tailDataNum = tilingData.bigTailDataNum;
        this->processDataNum_computes = tilingData.bigprocessDataNum_computes;
        this->tailprocessDataNum_computes = tilingData.tailbigprocessDataNum_computes;
    } else {
        this->coreDataNum = tilingData.smallCoreDataNum;
        this->tileNum = tilingData.finalSmallTileNum;
        this->tailDataNum = tilingData.smallTailDataNum;
        this->processDataNum_computes = tilingData.smallprocessDataNum_computes;
        this->tailprocessDataNum_computes = tilingData.tailsmallprocessDataNum_computes;
    }
    this->tileDataNum = tilingData.tileDataNum;

    // 全局偏移量
    uint32_t globalOffset = 0;
    if (coreIdx < tilingData.tailBlockNum) {
        globalOffset = coreIdx * tilingData.bigCoreDataNum;
    } else {
        globalOffset = tilingData.tailBlockNum * tilingData.bigCoreDataNum + 
                      (coreIdx - tilingData.tailBlockNum) * tilingData.smallCoreDataNum;
    }

    // 绑定全局缓冲区
    // 0 --> float16
    if (dataType == 0) {
        auto gradOutputHalf = reinterpret_cast<__gm__ half*>(gradOutput);
        auto selfHalf = reinterpret_cast<__gm__ half*>(self);
        auto gradInputHalf = reinterpret_cast<__gm__ half*>(gradInput);
        
        gradOutputGmHalf.SetGlobalBuffer(gradOutputHalf + globalOffset, this->coreDataNum);
        selfGmHalf.SetGlobalBuffer(selfHalf + globalOffset, this->coreDataNum);
        gradInputGmHalf.SetGlobalBuffer(gradInputHalf + globalOffset, this->coreDataNum);
    // 1 --> float32
    } else if (dataType == 1) {
        auto gradOutputFloat = reinterpret_cast<__gm__ float*>(gradOutput);
        auto selfFloat = reinterpret_cast<__gm__ float*>(self);
        auto gradInputFloat = reinterpret_cast<__gm__ float*>(gradInput);
        
        gradOutputGmFloat.SetGlobalBuffer(gradOutputFloat + globalOffset, this->coreDataNum);
        selfGmFloat.SetGlobalBuffer(selfFloat + globalOffset, this->coreDataNum);
        gradInputGmFloat.SetGlobalBuffer(gradInputFloat + globalOffset, this->coreDataNum);
    // 2 --> bfloat16
    } else if (dataType == 2) {
        auto gradOutputBf16 = reinterpret_cast<__gm__ bfloat16_t*>(gradOutput);
        auto selfBf16 = reinterpret_cast<__gm__ bfloat16_t*>(self);
        auto gradInputBf16 = reinterpret_cast<__gm__ bfloat16_t*>(gradInput);

        gradOutputGmBf16.SetGlobalBuffer(gradOutputBf16 + globalOffset, this->coreDataNum);
        selfGmBf16.SetGlobalBuffer(selfBf16 + globalOffset, this->coreDataNum);
        gradInputGmBf16.SetGlobalBuffer(gradInputBf16 + globalOffset, this->coreDataNum);
    }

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
    pipe->InitBuffer(selfQueue, BUFFER_NUM, bufferSizeCopy);
    pipe->InitBuffer(gradInputQueue, BUFFER_NUM, bufferSizeCopy);
    
    // 3 --> 申请3个连续长度为bufferSizeCompute 缓冲区
    pipe->InitBuffer(mainComputeBuf, bufferSizeCompute * 3);
    pipe->InitBuffer(intermediateBuf, bufferSizeCompute);
    // 4 --> 除4是因为mask使用int占空间为float的1/4
    pipe->InitBuffer(maskBuf, bufferSizeCompute / 4);
    pipe->InitBuffer(tempBuf1, bufferSizeCompute);
    pipe->InitBuffer(tempBuf2, bufferSizeCompute);
}

__aicore__ inline void KernelSoftplusV2Grad::Process() {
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

__aicore__ inline void KernelSoftplusV2Grad::CopyIn(int32_t progress) {
    // host侧已处理对齐，kernel侧直接使用实际数据长度
    uint32_t copyLength = this->processDataNum;
    uint32_t offset = progress * this->tileDataNum;
    
    // 0 --> float16
    if constexpr(dataType == 0) {
        LocalTensor<half> gradOutputLocal = gradOutputQueue.AllocTensor<half>();
        LocalTensor<half> selfLocal = selfQueue.AllocTensor<half>();
        // 直接使用实际长度，host侧已确保对齐
        DataCopy(gradOutputLocal, gradOutputGmHalf[offset], copyLength);
        DataCopy(selfLocal, selfGmHalf[offset], copyLength);
        gradOutputQueue.EnQue(gradOutputLocal);
        selfQueue.EnQue(selfLocal);
    // 1 --> float32
    } else if constexpr(dataType == 1) {
        LocalTensor<float> gradOutputLocal = gradOutputQueue.AllocTensor<float>();
        LocalTensor<float> selfLocal = selfQueue.AllocTensor<float>();
        DataCopy(gradOutputLocal, gradOutputGmFloat[offset], copyLength);
        DataCopy(selfLocal, selfGmFloat[offset], copyLength);
        gradOutputQueue.EnQue(gradOutputLocal);
        selfQueue.EnQue(selfLocal);
    // 2 --> bfloat16
    } else if constexpr(dataType == 2) {
        LocalTensor<bfloat16_t> gradOutputLocal = gradOutputQueue.AllocTensor<bfloat16_t>();
        LocalTensor<bfloat16_t> selfLocal = selfQueue.AllocTensor<bfloat16_t>();
        DataCopy(gradOutputLocal, gradOutputGmBf16[offset], copyLength);
        DataCopy(selfLocal, selfGmBf16[offset], copyLength);
        gradOutputQueue.EnQue(gradOutputLocal);
        selfQueue.EnQue(selfLocal);
    }
}

__aicore__ inline void KernelSoftplusV2Grad::CopyOut(int32_t progress) {
    // host侧已处理对齐，kernel侧直接使用实际数据长度
    uint32_t copyLength = this->processDataNum;
    uint32_t offset = progress * this->tileDataNum;
    
    // 0 --> float16
    if constexpr(dataType == 0) {
        LocalTensor<half> yLocal = gradInputQueue.DeQue<half>();
        DataCopy(gradInputGmHalf[offset], yLocal, copyLength);
        gradInputQueue.FreeTensor(yLocal);
    // 1 --> float32
    } else if constexpr(dataType == 1) {
        LocalTensor<float> yLocal = gradInputQueue.DeQue<float>();
        DataCopy(gradInputGmFloat[offset], yLocal, copyLength);
        gradInputQueue.FreeTensor(yLocal);
    // 2 --> bfloat16
    } else if constexpr(dataType == 2) {
        LocalTensor<bfloat16_t> yLocal = gradInputQueue.DeQue<bfloat16_t>();
        DataCopy(gradInputGmBf16[offset], yLocal, copyLength);
        gradInputQueue.FreeTensor(yLocal);
    }
}

__aicore__ inline void KernelSoftplusV2Grad::Compute(int32_t progress) {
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
    LocalTensor<float> selfFloat = mainCompute[tensorSize];
    LocalTensor<float> gradInputFloat = mainCompute[tensorSize * 2];

    // 数据类型转换
    // 0 --> float16
    if constexpr(dataType == 0) {
        LocalTensor<half> gradOutputLocal = gradOutputQueue.DeQue<half>();
        LocalTensor<half> selfLocal = selfQueue.DeQue<half>();
        Cast(gradOutputFloat, gradOutputLocal, RoundMode::CAST_NONE, this->processDataNum);
        Cast(selfFloat, selfLocal, RoundMode::CAST_NONE, this->processDataNum);
        gradOutputQueue.FreeTensor(gradOutputLocal);
        selfQueue.FreeTensor(selfLocal);
    // 1 --> float32
    } else if constexpr(dataType == 1) {
        LocalTensor<float> gradOutputLocal = gradOutputQueue.DeQue<float>();
        LocalTensor<float> selfLocal = selfQueue.DeQue<float>();
        DataCopy(gradOutputFloat, gradOutputLocal, this->processDataNum);
        DataCopy(selfFloat, selfLocal, this->processDataNum);
        gradOutputQueue.FreeTensor(gradOutputLocal);
        selfQueue.FreeTensor(selfLocal);
    // 2 --> bfloat16
    } else if constexpr(dataType == 2) {
        LocalTensor<bfloat16_t> gradOutputLocal = gradOutputQueue.DeQue<bfloat16_t>();
        LocalTensor<bfloat16_t> selfLocal = selfQueue.DeQue<bfloat16_t>();
        Cast(gradOutputFloat, gradOutputLocal, RoundMode::CAST_NONE, this->processDataNum);
        Cast(selfFloat, selfLocal, RoundMode::CAST_NONE, this->processDataNum);
        gradOutputQueue.FreeTensor(gradOutputLocal);
        selfQueue.FreeTensor(selfLocal);
    }

    // 优化后的计算流程
    Muls(intermediate, selfFloat, this->betaVal, computeLength);
    CompareScalar(linearMask, intermediate, this->thresholdVal, CMPMODE::GT, computeLength);

    Muls(intermediate, intermediate, neg_one, computeLength);
    Exp(temp1, intermediate, computeLength);
    Adds(temp2, temp1, one_val, computeLength);

    Duplicate(intermediate, one_val, tensorSize);
    Div(temp1, intermediate, temp2, computeLength);

    Select(intermediate, linearMask, intermediate, temp1,
          SELMODE::VSEL_TENSOR_TENSOR_MODE, computeLength);

    Mul(gradInputFloat, gradOutputFloat, intermediate, computeLength);

    // 结果类型转换
    // 0 --> float16
    if constexpr(dataType == 0) {
        LocalTensor<half> outputLocal = gradInputQueue.AllocTensor<half>();
        Cast(outputLocal, gradInputFloat, RoundMode::CAST_RINT, this->processDataNum);
        gradInputQueue.EnQue(outputLocal);
    // 1 --> float32
    } else if constexpr(dataType == 1) {
        LocalTensor<float> outputLocal = gradInputQueue.AllocTensor<float>();
        DataCopy(outputLocal, gradInputFloat, this->processDataNum);
        gradInputQueue.EnQue(outputLocal);
    // 2 --> float32
    } else if constexpr(dataType == 2) {
        LocalTensor<bfloat16_t> outputLocal = gradInputQueue.AllocTensor<bfloat16_t>();
        Cast(outputLocal, gradInputFloat, RoundMode::CAST_RINT, this->processDataNum);
        gradInputQueue.EnQue(outputLocal);
    }
}

extern "C" __global__ __aicore__ void softplus_v2_grad(GM_ADDR gradOutput, GM_ADDR self, GM_ADDR gradInput,
                                                       GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(SoftplusV2GradTilingData);
    GET_TILING_DATA_WITH_STRUCT(SoftplusV2GradTilingData, tilingData, tiling);
    
    TPipe pipe;
    KernelSoftplusV2Grad op;
    op.Init(&pipe, gradOutput, self, gradInput, workspace, tilingData);
    op.Process();
}