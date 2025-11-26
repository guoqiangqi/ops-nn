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
 * \file softplus_backward.h
 * \brief
 */


 #ifndef SOFTPLUS_BACKWARD_KERNEL_H
#define SOFTPLUS_BACKWARD_KERNEL_H

// 仅保留Kernel端必要头文件，移除Host端依赖
#include "kernel_operator.h"
#include <cmath>
#include "softplus_backward_tiling_data.h" // 改用Kernel端纯结构体
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t BLOCK_SIZE = 32;

#if defined(__CCE_KT_TEST__)
using bfloat16 = uint16_t;
#else
using bfloat16 = uint16_t;
#endif

class KernelSoftplusBackward {
public:
    __aicore__ inline KernelSoftplusBackward() {}

    // 入参改为Kernel端纯结构体
    __aicore__ inline void Init(GM_ADDR gradOutput, GM_ADDR self, GM_ADDR gradInput, GM_ADDR workspace,
                               const SoftplusBackwardTilingData& tilingData);

    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);
    __aicore__ inline float Bf16ToFloat(bfloat16 bf_val);
    __aicore__ inline bfloat16 FloatToBf16(float f_val);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradOutputQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> selfQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> gradInputQueue;
    
    // 计算缓冲区
    TBuf<QuePosition::VECCALC> betaSelfBuf;
    TBuf<QuePosition::VECCALC> expNegBetaSelfBuf;
    TBuf<QuePosition::VECCALC> onePlusExpBuf;
    TBuf<QuePosition::VECCALC> sigmoidBuf;
    TBuf<QuePosition::VECCALC> thresholdBuf;
    TBuf<QuePosition::VECCALC> maskBuf;
    TBuf<QuePosition::VECCALC> safeBetaSelfBuf;
    TBuf<QuePosition::VECCALC> tempBuf1;
    TBuf<QuePosition::VECCALC> tempBuf2;
    TBuf<QuePosition::VECCALC> selectResultBuf;
    TBuf<QuePosition::VECCALC> gradOutputFloatBuf;
    TBuf<QuePosition::VECCALC> selfFloatBuf;
    TBuf<QuePosition::VECCALC> gradInputFloatBuf;
    TBuf<QuePosition::VECCALC> constantOneBuf;
    TBuf<QuePosition::VECCALC> negBetaSelfBuf;
    TBuf<QuePosition::VECCALC> divNumeratorBuf;
    TBuf<QuePosition::VECCALC> divDenominatorBuf;

    // 全局张量
    GlobalTensor<half> gradOutputGmHalf;
    GlobalTensor<half> selfGmHalf;
    GlobalTensor<half> gradInputGmHalf;
    GlobalTensor<float> gradOutputGmFloat;
    GlobalTensor<float> selfGmFloat;
    GlobalTensor<float> gradInputGmFloat;
    GlobalTensor<bfloat16> gradOutputGmBf16;
    GlobalTensor<bfloat16> selfGmBf16;
    GlobalTensor<bfloat16> gradInputGmBf16;
    
    // 运行时参数（从TilingData赋值）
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

// 全局Kernel入口函数声明
extern "C" __global__ __aicore__ void softplus_backward(GM_ADDR gradOutput, GM_ADDR self, GM_ADDR gradInput,
                                                       GM_ADDR workspace, GM_ADDR tiling);

#endif // SOFTPLUS_BACKWARD_KERNEL_H