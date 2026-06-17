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
constexpr uint32_t BLOCK_SIZE = 512;  // 改为512字节对齐

template <typename T>
class KernelSoftplusGrad {
   public:
    __aicore__ inline KernelSoftplusGrad() {}
    __aicore__ inline void Init(AscendC::TPipe* pipeIn, GM_ADDR gradOutput, GM_ADDR inputFeatures, GM_ADDR gradInput, GM_ADDR workspace,
                                const SoftplusGradTilingData& tilingData);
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

extern "C" __global__ __aicore__ void softplus_grad(GM_ADDR gradOutput, GM_ADDR inputFeatures, GM_ADDR gradInput,
                                                   GM_ADDR workspace, GM_ADDR tiling);

#endif  // SOFTPLUS_GRAD_KERNEL_H