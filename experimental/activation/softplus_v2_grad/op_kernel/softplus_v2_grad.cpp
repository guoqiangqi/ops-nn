/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "softplus_v2_grad.h"

__aicore__ inline uint32_t AlignSize(uint32_t size, uint32_t alignment) {
    return (size + alignment - 1) / alignment * alignment;
}

__aicore__ inline void KernelSoftplusV2Grad::Init(TPipe* pipeIn, GM_ADDR gradOutput, GM_ADDR self, GM_ADDR gradInput, GM_ADDR workspace,
                                                   const SoftplusV2GradTilingData& tilingData) {
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
    
    this->pipe = pipeIn;  // 使用外部传入的TPipe指针
    uint32_t coreIdx = GetBlockIdx();
    this->betaVal = tilingData.beta;
    this->thresholdVal = tilingData.threshold;
    this->dataType = tilingData.dataType;
    this->typeLength = tilingData.typeLength;

    // 核心数据分配（无修改）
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

    // 全局偏移量（无修改）
    uint32_t globalOffset = 0;
    if (coreIdx < tilingData.tailBlockNum) {
        globalOffset = coreIdx * tilingData.bigCoreDataNum;
    } else {
        globalOffset = tilingData.tailBlockNum * tilingData.bigCoreDataNum + (coreIdx - tilingData.tailBlockNum) * tilingData.smallCoreDataNum;
    }

    // 绑定全局缓冲区（无修改）
    if (dataType == 0) {
        auto gradOutputHalf = reinterpret_cast<__gm__ half*>(gradOutput);
        auto selfHalf = reinterpret_cast<__gm__ half*>(self);
        auto gradInputHalf = reinterpret_cast<__gm__ half*>(gradInput);
        
        gradOutputGmHalf.SetGlobalBuffer(gradOutputHalf + globalOffset, this->coreDataNum);
        selfGmHalf.SetGlobalBuffer(selfHalf + globalOffset, this->coreDataNum);
        gradInputGmHalf.SetGlobalBuffer(gradInputHalf + globalOffset, this->coreDataNum);
    } else if (dataType == 1) {
        auto gradOutputFloat = reinterpret_cast<__gm__ float*>(gradOutput);
        auto selfFloat = reinterpret_cast<__gm__ float*>(self);
        auto gradInputFloat = reinterpret_cast<__gm__ float*>(gradInput);
        
        gradOutputGmFloat.SetGlobalBuffer(gradOutputFloat + globalOffset, this->coreDataNum);
        selfGmFloat.SetGlobalBuffer(selfFloat + globalOffset, this->coreDataNum);
        gradInputGmFloat.SetGlobalBuffer(gradInputFloat + globalOffset, this->coreDataNum);
    } else if (dataType == 2) {
        auto gradOutputBf16 = reinterpret_cast<__gm__ bfloat16_t*>(gradOutput);
        auto selfBf16 = reinterpret_cast<__gm__ bfloat16_t*>(self);
        auto gradInputBf16 = reinterpret_cast<__gm__ bfloat16_t*>(gradInput);

        gradOutputGmBf16.SetGlobalBuffer(gradOutputBf16 + globalOffset, this->coreDataNum);
        selfGmBf16.SetGlobalBuffer(selfBf16 + globalOffset, this->coreDataNum);
        gradInputGmBf16.SetGlobalBuffer(gradInputBf16 + globalOffset, this->coreDataNum);
    }

    // 对齐参数（保持现有对齐方式：计算对齐256，数据拷贝对齐32）
    uint32_t dataCopyAlignment = 32;
    uint32_t computeAlignment = 256;
    uint32_t bufferSizeCompute = AlignSize(this->processDataNum_computes * sizeof(float), computeAlignment);
    uint32_t bufferSizeCopy = AlignSize(this->tileDataNum * typeLength, dataCopyAlignment);

    // 使用TPipe指针初始化缓冲区（参考Softplus算子）
    pipe->InitBuffer(gradOutputQueue, BUFFER_NUM, bufferSizeCopy);
    pipe->InitBuffer(selfQueue, BUFFER_NUM, bufferSizeCopy);
    pipe->InitBuffer(gradInputQueue, BUFFER_NUM, bufferSizeCopy);
    
    // 优化后的计算缓冲区初始化（减少到5个，参考Softplus算子的缓冲区设计）
    pipe->InitBuffer(mainComputeBuf, bufferSizeCompute * 3);    // 用于存储输入输出浮点数据
    pipe->InitBuffer(intermediateBuf, bufferSizeCompute);       // 主要中间计算结果
    pipe->InitBuffer(maskBuf, bufferSizeCompute / 4);           // 掩码缓冲区（uint8类型，大小减半）
    pipe->InitBuffer(tempBuf1, bufferSizeCompute);              // 临时计算缓冲区
    pipe->InitBuffer(tempBuf2, bufferSizeCompute);              // 临时计算缓冲区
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
    uint32_t alignedCopyLength = AlignSize(this->processDataNum, 32 / typeLength);
    uint32_t offset = progress * this->tileDataNum;
    
    if (dataType == 0) {
        LocalTensor<half> gradOutputLocal = gradOutputQueue.AllocTensor<half>();
        LocalTensor<half> selfLocal = selfQueue.AllocTensor<half>();
        DataCopy(gradOutputLocal, gradOutputGmHalf[offset], alignedCopyLength);
        DataCopy(selfLocal, selfGmHalf[offset], alignedCopyLength);
        gradOutputQueue.EnQue(gradOutputLocal);
        selfQueue.EnQue(selfLocal);
    } else if (dataType == 1) {
        LocalTensor<float> gradOutputLocal = gradOutputQueue.AllocTensor<float>();
        LocalTensor<float> selfLocal = selfQueue.AllocTensor<float>();
        DataCopy(gradOutputLocal, gradOutputGmFloat[offset], alignedCopyLength);
        DataCopy(selfLocal, selfGmFloat[offset], alignedCopyLength);
        gradOutputQueue.EnQue(gradOutputLocal);
        selfQueue.EnQue(selfLocal);
    } else if (dataType == 2) {
        LocalTensor<bfloat16_t> gradOutputLocal = gradOutputQueue.AllocTensor<bfloat16_t>();
        LocalTensor<bfloat16_t> selfLocal = selfQueue.AllocTensor<bfloat16_t>();
        DataCopy(gradOutputLocal, gradOutputGmBf16[offset], alignedCopyLength);
        DataCopy(selfLocal, selfGmBf16[offset], alignedCopyLength);
        gradOutputQueue.EnQue(gradOutputLocal);
        selfQueue.EnQue(selfLocal);
    }
}

__aicore__ inline void KernelSoftplusV2Grad::CopyOut(int32_t progress) {
    uint32_t alignedCopyLength = AlignSize(this->processDataNum, 32 / typeLength);
    uint32_t offset = progress * this->tileDataNum;
    
    if (dataType == 0) {
        LocalTensor<half> yLocal = gradInputQueue.DeQue<half>();
        DataCopy(gradInputGmHalf[offset], yLocal, alignedCopyLength);
        gradInputQueue.FreeTensor(yLocal);
    } else if (dataType == 1) {
        LocalTensor<float> yLocal = gradInputQueue.DeQue<float>();
        DataCopy(gradInputGmFloat[offset], yLocal, alignedCopyLength);
        gradInputQueue.FreeTensor(yLocal);
    } else if (dataType == 2) {
        LocalTensor<bfloat16_t> yLocal = gradInputQueue.DeQue<bfloat16_t>();
        DataCopy(gradInputGmBf16[offset], yLocal, alignedCopyLength);
        gradInputQueue.FreeTensor(yLocal);
    }
}

__aicore__ inline void KernelSoftplusV2Grad::Compute(int32_t progress) {
    const float one_val = 1.0f;
    const float neg_one = -1.0f;
    uint32_t alignedComputeLength = AlignSize(this->processDataNum, 64);

    // 优化后的缓冲区使用（参考Softplus算子的缓冲区规划）
    LocalTensor<float> mainCompute = mainComputeBuf.Get<float>();
    LocalTensor<float> intermediate = intermediateBuf.Get<float>();
    LocalTensor<uint8_t> linearMask = maskBuf.Get<uint8_t>();
    LocalTensor<float> temp1 = tempBuf1.Get<float>();
    LocalTensor<float> temp2 = tempBuf2.Get<float>();

    // 计算mainCompute缓冲区的子张量用于不同的数据
    uint32_t tensorSize = this->currentProcessDataNumComputes * sizeof(float);
    LocalTensor<float> gradOutputFloat = mainCompute;
    LocalTensor<float> selfFloat = mainCompute[tensorSize];
    LocalTensor<float> gradInputFloat = mainCompute[tensorSize * 2];

    // 数据类型转换（无修改）
    if (dataType == 0) {
        LocalTensor<half> gradOutputLocal = gradOutputQueue.DeQue<half>();
        LocalTensor<half> selfLocal = selfQueue.DeQue<half>();
        Cast(gradOutputFloat, gradOutputLocal, RoundMode::CAST_NONE, this->processDataNum);
        Cast(selfFloat, selfLocal, RoundMode::CAST_NONE, this->processDataNum);
        gradOutputQueue.FreeTensor(gradOutputLocal);
        selfQueue.FreeTensor(selfLocal);
    } else if (dataType == 1) {
        LocalTensor<float> gradOutputLocal = gradOutputQueue.DeQue<float>();
        LocalTensor<float> selfLocal = selfQueue.DeQue<float>();
        DataCopy(gradOutputFloat, gradOutputLocal, this->processDataNum);
        DataCopy(selfFloat, selfLocal, this->processDataNum);
        gradOutputQueue.FreeTensor(gradOutputLocal);
        selfQueue.FreeTensor(selfLocal);
    } else if (dataType == 2) {
        LocalTensor<bfloat16_t> gradOutputLocal = gradOutputQueue.DeQue<bfloat16_t>();
        LocalTensor<bfloat16_t> selfLocal = selfQueue.DeQue<bfloat16_t>();
        Cast(gradOutputFloat, gradOutputLocal, RoundMode::CAST_NONE, this->processDataNum);
        Cast(selfFloat, selfLocal, RoundMode::CAST_NONE, this->processDataNum);
        gradOutputQueue.FreeTensor(gradOutputLocal);
        selfQueue.FreeTensor(selfLocal);
    }

    // 优化后的计算流程（参考Softplus算子的计算顺序）
    // 1. 计算βx并生成掩码
    Muls(intermediate, selfFloat, this->betaVal, alignedComputeLength);
    CompareScalar(linearMask, intermediate, this->thresholdVal, CMPMODE::GT, alignedComputeLength);

    // 2. 计算-βx（复用intermediate缓冲区）
    Muls(intermediate, intermediate, neg_one, alignedComputeLength);

    // 3. 计算exp(-βx)（使用temp1作为临时存储）
    Exp(temp1, intermediate, alignedComputeLength);

    // 4. 计算1 + exp(-βx)（使用temp2作为临时存储）
    Adds(temp2, temp1, one_val, alignedComputeLength);

    // 5. 计算sigmoid = 1 / (1 + exp(-βx))
    // 复用intermediate作为分子1的存储
    Duplicate(intermediate, one_val, this->currentProcessDataNumComputes);
    Div(temp1, intermediate, temp2, alignedComputeLength);

    // 6. 选择梯度因子（复用intermediate存储最终梯度因子）
    // 此时intermediate存储的是-βx，temp1存储的是sigmoid
    Select(intermediate, linearMask, intermediate, temp1,
          SELMODE::VSEL_TENSOR_TENSOR_MODE, alignedComputeLength);

    // 7. 最终梯度计算
    Mul(gradInputFloat, gradOutputFloat, intermediate, alignedComputeLength);

    // 8. 结果类型转换
    if (dataType == 0) {
        LocalTensor<half> outputLocal = gradInputQueue.AllocTensor<half>();
        Cast(outputLocal, gradInputFloat, RoundMode::CAST_RINT, this->processDataNum);
        gradInputQueue.EnQue(outputLocal);
    } else if (dataType == 1) {
        LocalTensor<float> outputLocal = gradInputQueue.AllocTensor<float>();
        DataCopy(outputLocal, gradInputFloat, this->processDataNum);
        gradInputQueue.EnQue(outputLocal);
    } else if (dataType == 2) {
        LocalTensor<bfloat16_t> outputLocal = gradInputQueue.AllocTensor<bfloat16_t>();
        Cast(outputLocal, gradInputFloat, RoundMode::CAST_RINT, this->processDataNum);
        gradInputQueue.EnQue(outputLocal);
    }
}

extern "C" __global__ __aicore__ void softplus_v2_grad(GM_ADDR gradOutput, GM_ADDR self, GM_ADDR gradInput,
                                                       GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(SoftplusV2GradTilingData);
    GET_TILING_DATA_WITH_STRUCT(SoftplusV2GradTilingData, tilingData, tiling);
    
    // 参考Softplus算子，在kernel类外创建TPipe对象
    TPipe pipe;
    KernelSoftplusV2Grad op;
    op.Init(&pipe, gradOutput, self, gradInput, workspace, tilingData);
    op.Process();
}