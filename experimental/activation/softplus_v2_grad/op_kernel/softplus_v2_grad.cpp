/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file softplus_v2_grad.cpp
 * \brief
 */


#include "softplus_v2_grad.h"

// 对齐计算函数
__aicore__ inline uint32_t AlignSize(uint32_t size, uint32_t alignment) {
    return (size + alignment - 1) / alignment * alignment;
}

__aicore__ inline void KernelSoftplusV2Grad::Init(GM_ADDR gradOutput, GM_ADDR self, GM_ADDR gradInput, GM_ADDR workspace,
                                                   const SoftplusV2GradTilingData& tilingData) {
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
    
    uint32_t coreIdx = GetBlockIdx();
    this->betaVal = tilingData.beta;
    this->thresholdVal = tilingData.threshold;
    this->dataType = tilingData.dataType;
    this->typeLength = tilingData.typeLength;

    // 核心数据分配（大核/小核）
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

    // 计算全局偏移量
    uint32_t globalOffset = 0;
    if (coreIdx < tilingData.tailBlockNum) {
        globalOffset = coreIdx * tilingData.bigCoreDataNum;
    } else {
        globalOffset = tilingData.tailBlockNum * tilingData.bigCoreDataNum + (coreIdx - tilingData.tailBlockNum) * tilingData.smallCoreDataNum;
    }

    // 绑定全局缓冲区（按数据类型区分）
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

    // 关键修复：确保缓冲区大小满足对齐要求
    uint32_t dataCopyAlignment = 32;    // DataCopy需要32字节对齐
    uint32_t computeAlignment = 256;    // Compare需要256字节对齐
    
    // 计算对齐后的缓冲区大小
    uint32_t bufferSizeCompute = AlignSize(this->processDataNum_computes * sizeof(float), computeAlignment);
    uint32_t bufferSizeCopy = AlignSize(this->tileDataNum * typeLength, dataCopyAlignment);

    // 初始化队列缓冲区
    pipe.InitBuffer(gradOutputQueue, BUFFER_NUM, bufferSizeCopy);
    pipe.InitBuffer(selfQueue, BUFFER_NUM, bufferSizeCopy);
    pipe.InitBuffer(gradInputQueue, BUFFER_NUM, bufferSizeCopy);
    
    // 初始化计算缓冲区（确保256字节对齐）
    pipe.InitBuffer(betaSelfBuf, bufferSizeCompute);
    pipe.InitBuffer(expNegBetaSelfBuf, bufferSizeCompute);
    pipe.InitBuffer(onePlusExpBuf, bufferSizeCompute);
    pipe.InitBuffer(sigmoidBuf, bufferSizeCompute);
    pipe.InitBuffer(thresholdBuf, bufferSizeCompute);
    pipe.InitBuffer(maskBuf, bufferSizeCompute);
    pipe.InitBuffer(safeBetaSelfBuf, bufferSizeCompute);
    pipe.InitBuffer(tempBuf1, bufferSizeCompute);
    pipe.InitBuffer(tempBuf2, bufferSizeCompute);
    pipe.InitBuffer(selectResultBuf, bufferSizeCompute);
    pipe.InitBuffer(gradOutputFloatBuf, bufferSizeCompute);
    pipe.InitBuffer(selfFloatBuf, bufferSizeCompute);
    pipe.InitBuffer(gradInputFloatBuf, bufferSizeCompute);
    pipe.InitBuffer(constantOneBuf, bufferSizeCompute);
    pipe.InitBuffer(negBetaSelfBuf, bufferSizeCompute);
    pipe.InitBuffer(divNumeratorBuf, bufferSizeCompute);
    pipe.InitBuffer(divDenominatorBuf, bufferSizeCompute);
}

__aicore__ inline void KernelSoftplusV2Grad::Process() {
    int32_t loopCount = this->tileNum;
    
    // 处理完整Tile
    for (int32_t i = 0; i < loopCount - 1; i++) {
        this->processDataNum = this->tileDataNum;
        this->currentProcessDataNumComputes = this->processDataNum_computes;
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
    
    // 处理Tail Tile
    this->processDataNum = this->tailDataNum;
    this->currentProcessDataNumComputes = this->tailprocessDataNum_computes;
    CopyIn(loopCount - 1);
    Compute(loopCount - 1);
    CopyOut(loopCount - 1);
}

__aicore__ inline void KernelSoftplusV2Grad::CopyIn(int32_t progress) {
    // 确保拷贝长度32字节对齐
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
    // 确保拷贝长度32字节对齐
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

// __aicore__ inline float KernelSoftplusV2Grad::Bf16ToFloat(bfloat16_t bf_val) {
//     uint32_t tmp = (static_cast<uint32_t>(bf_val) << 16);
//     return *reinterpret_cast<float*>(&tmp);
// }

// __aicore__ inline bfloat16_t KernelSoftplusV2Grad::FloatToBf16(float f_val) {
//     uint32_t tmp = *reinterpret_cast<uint32_t*>(&f_val);
//     uint32_t rounding_bias = ((tmp >> 16) & 1) + 0x7FFF;
//     tmp += rounding_bias;
//     return static_cast<bfloat16_t>(tmp >> 16);
// }

__aicore__ inline void KernelSoftplusV2Grad::Compute(int32_t progress) {
    const float zero = 0.0f;
    const float one_val = 1.0f;
    const float neg_one = -1.0f;

    // 确保计算数据个数满足256字节对齐（Compare操作要求）
    uint32_t alignedComputeLength = AlignSize(this->processDataNum, 64); // 64个float满足256字节对齐

    // 初始化计算缓冲区
    LocalTensor<float> gradOutputFloat = gradOutputFloatBuf.Get<float>();
    LocalTensor<float> selfFloat = selfFloatBuf.Get<float>();
    LocalTensor<float> gradInputFloat = gradInputFloatBuf.Get<float>();
    Duplicate(gradOutputFloat, zero, this->currentProcessDataNumComputes);
    Duplicate(selfFloat, zero, this->currentProcessDataNumComputes);
    Duplicate(gradInputFloat, zero, this->currentProcessDataNumComputes);

    // 数据类型转换（统一转为float计算）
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
        // for (uint32_t i = 0; i < this->processDataNum; ++i) {
        //     gradOutputFloat.SetValue(i, Bf16ToFloat(gradOutputLocal.GetValue(i)));
        //     selfFloat.SetValue(i, Bf16ToFloat(selfLocal.GetValue(i)));
        // }
        gradOutputQueue.FreeTensor(gradOutputLocal);
        selfQueue.FreeTensor(selfLocal);
    }

    // 1. 计算 beta * self
    LocalTensor<float> betaSelf = betaSelfBuf.Get<float>();
    Duplicate(betaSelf, zero, this->currentProcessDataNumComputes);
    Muls(betaSelf, selfFloat, this->betaVal, alignedComputeLength);

    // 2. 创建常量张量
    LocalTensor<float> constantOneTensor = constantOneBuf.Get<float>();
    Duplicate(constantOneTensor, one_val, this->currentProcessDataNumComputes);
    LocalTensor<float> thresholdTensor = thresholdBuf.Get<float>();
    Duplicate(thresholdTensor, this->thresholdVal, this->currentProcessDataNumComputes);

    // 3. 生成线性分支掩码（beta*self > threshold 时走线性分支）
    LocalTensor<uint8_t> linearMask = maskBuf.Get<uint8_t>();
    Compare(linearMask, betaSelf, thresholdTensor, CMPMODE::GT, alignedComputeLength);

    // 4. 高精度Sigmoid计算：1/(1+exp(-beta*self))
    LocalTensor<float> sigmoid = sigmoidBuf.Get<float>();
    Duplicate(sigmoid, zero, this->currentProcessDataNumComputes);
    
    // 计算 -beta*self
    LocalTensor<float> negBetaSelf = negBetaSelfBuf.Get<float>();
    Duplicate(negBetaSelf, zero, this->currentProcessDataNumComputes);
    Muls(negBetaSelf, betaSelf, neg_one, alignedComputeLength);

    // 溢出保护
    float expSafeThreshold = (dataType == 2) ? 80.0f : 50.0f;
    LocalTensor<float> maxThresholdTensor = tempBuf1.Get<float>();
    Duplicate(maxThresholdTensor, expSafeThreshold, this->currentProcessDataNumComputes);
    LocalTensor<float> safeNegBetaSelf = safeBetaSelfBuf.Get<float>();
    Min(safeNegBetaSelf, negBetaSelf, maxThresholdTensor, alignedComputeLength);

    // 计算 exp(-beta*self)
    LocalTensor<float> expNegBetaSelf = expNegBetaSelfBuf.Get<float>();
    Exp(expNegBetaSelf, safeNegBetaSelf, alignedComputeLength);

    // 计算 1 + exp(-beta*self)
    LocalTensor<float> onePlusExp = onePlusExpBuf.Get<float>();
    Adds(onePlusExp, expNegBetaSelf, one_val, alignedComputeLength);

    // 高精度除法（替代Reciprocal提升精度）
    LocalTensor<float> numerator = divNumeratorBuf.Get<float>();
    LocalTensor<float> denominator = divDenominatorBuf.Get<float>();
    Duplicate(numerator, one_val, this->currentProcessDataNumComputes);
    DataCopy(denominator, onePlusExp, alignedComputeLength);
    Div(sigmoid, numerator, denominator, alignedComputeLength);

    // 5. 选择梯度因子（线性分支：1.0；非线性分支：sigmoid）
    LocalTensor<float> gradFactor = selectResultBuf.Get<float>();
    Select(gradFactor, linearMask, constantOneTensor, sigmoid,
          SELMODE::VSEL_TENSOR_TENSOR_MODE, alignedComputeLength);

    // 6. 最终梯度计算：gradInput = gradOutput * gradFactor
    Mul(gradInputFloat, gradOutputFloat, gradFactor, alignedComputeLength);

    // 7. 结果类型转换并入队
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
        // for (uint32_t i = 0; i < this->processDataNum; ++i) {
        //     outputLocal.SetValue(i, FloatToBf16(gradInputFloat.GetValue(i)));
        // }
        gradInputQueue.EnQue(outputLocal);
    }
}

// 全局Kernel入口函数
extern "C" __global__ __aicore__ void softplus_v2_grad(GM_ADDR gradOutput, GM_ADDR self, GM_ADDR gradInput,
                                                       GM_ADDR workspace, GM_ADDR tiling) {
    // 从GM内存读取Tiling参数
    REGISTER_TILING_DEFAULT(SoftplusV2GradTilingData);
    GET_TILING_DATA_WITH_STRUCT(SoftplusV2GradTilingData, tilingData, tiling);
    
    KernelSoftplusV2Grad op;
    op.Init(gradOutput, self, gradInput, workspace, tilingData);
    op.Process();
}