/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SOFTPLUS_BACKWARD_KERNEL_H
#define SOFTPLUS_BACKWARD_KERNEL_H

#include "kernel_operator.h"
#include <cmath>
#include "softplus_v2_grad_tiling_data.h"
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t BLOCK_SIZE = 32;

class KernelSoftplusV2Grad {
public:
    __aicore__ inline KernelSoftplusV2Grad() {}
    __aicore__ inline void Init(TPipe* pipeIn, GM_ADDR gradOutput, GM_ADDR self, GM_ADDR gradInput, GM_ADDR workspace,
                               const SoftplusV2GradTilingData& tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);

private:
    TPipe* pipe;  // 改为指针，指向外部TPipe对象
    TQue<QuePosition::VECIN, BUFFER_NUM> gradOutputQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> selfQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> gradInputQueue;
    
    // 进一步优化缓冲区（参考Softplus算子，减少到5个）
    TBuf<QuePosition::VECCALC> mainComputeBuf;     // 复用：gradOutputFloat/selfFloat/gradInputFloat
    TBuf<QuePosition::VECCALC> intermediateBuf;    // 复用：betaSelf/negBetaSelf/onePlusExp/sigmoid
    TBuf<QuePosition::VECCALC> maskBuf;
    TBuf<QuePosition::VECCALC> tempBuf1;           // 临时计算缓冲区
    TBuf<QuePosition::VECCALC> tempBuf2;           // 临时计算缓冲区

    // 全局张量（保持不变）
    GlobalTensor<half> gradOutputGmHalf;
    GlobalTensor<half> selfGmHalf;
    GlobalTensor<half> gradInputGmHalf;
    GlobalTensor<float> gradOutputGmFloat;
    GlobalTensor<float> selfGmFloat;
    GlobalTensor<float> gradInputGmFloat;
    GlobalTensor<bfloat16_t> gradOutputGmBf16;
    GlobalTensor<bfloat16_t> selfGmBf16;
    GlobalTensor<bfloat16_t> gradInputGmBf16;
    
    // 运行时参数（保持不变）
    uint32_t dataType;
    uint32_t typeLength;
    uint32_t coreDataNum;
    uint32_t tileNum;
    uint32_t tileDataNum;
    uint32_t tailDataNum;
    uint32_t processDataNum;
    uint32_t processDataNum_computes;
    uint32_t tailprocessDataNum_computes;
    uint32_t currentProcessDataNumComputes;
    float betaVal;
    float thresholdVal;
};

extern "C" __global__ __aicore__ void softplus_v2_grad(GM_ADDR gradOutput, GM_ADDR self, GM_ADDR gradInput,
                                                       GM_ADDR workspace, GM_ADDR tiling);

#endif // SOFTPLUS_BACKWARD_KERNEL_H