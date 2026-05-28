/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file swiglu_group_quant_grad.h
 * \brief SwiGLU Group Dynamic Quant Backward kernel for Ascend 950 (A5)
 */

#ifndef SWIGLU_GROUP_QUANT_GRAD_H
#define SWIGLU_GROUP_QUANT_GRAD_H

#include "kernel_operator.h"

namespace SwigluGroupQuantGrad {
using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t SPLIT_NUM = 2;
constexpr uint32_t BLOCK_SIZE = 32;
constexpr uint32_t ALIGN_NUM = 8;

template <typename T>
class SwigluGroupQuantGrad {
public:
    __aicore__ inline SwigluGroupQuantGrad() {}
    
    __aicore__ inline void Init(GM_ADDR gradY, GM_ADDR x, GM_ADDR topkWeight, GM_ADDR yOrigin,
                                GM_ADDR groupIndex, GM_ADDR gradX, GM_ADDR gradWeight,
                                GM_ADDR workspace, const SwigluGroupQuantGradTilingData *tiling);
    
    __aicore__ inline void Process();

private:
    __aicore__ inline void ParseTilingData(const SwigluGroupQuantGradTilingData *tiling);
    
    __aicore__ inline void InitBuffer();
    
    __aicore__ inline void CopyInGradY(uint32_t tokenIdx, uint32_t hTileIdx);
    
    __aicore__ inline void CopyInX(uint32_t tokenIdx, uint32_t hTileIdx);
    
    __aicore__ inline void CopyInTopkWeight(uint32_t tokenIdx);
    
    __aicore__ inline void CopyInYOrigin(uint32_t tokenIdx, uint32_t hTileIdx);
    
    __aicore__ inline void ComputeSiLUGrad(uint32_t computeSize);
    
    __aicore__ inline void ComputeGradX(uint32_t computeSize);
    
    __aicore__ inline void ApplyClampMask(uint32_t computeSize);
    
    __aicore__ inline void ComputeGradWeight(uint32_t tokenIdx);
    
    __aicore__ inline void CopyOutGradX(uint32_t tokenIdx, uint32_t hTileIdx);
    
    __aicore__ inline void CopyOutGradWeight(uint32_t tokenIdx);

    TPipe pipe;
    
    TQue<QuePosition::VECIN, BUFFER_NUM> gradYQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> xQueue;
    TQue<QuePosition::VECIN, 1> topkWeightQueue;
    TQue<QuePosition::VECIN, 1> yOriginQueue;
    TQue<QuePosition::VECOUT, 1> gradX0Queue;
    TQue<QuePosition::VECOUT, 1> gradX1Queue;
    TQue<QuePosition::VECOUT, 1> gradWeightQueue;
    
    TBuf<QuePosition::VECCALC> x0Buf;
    TBuf<QuePosition::VECCALC> x1Buf;
    TBuf<QuePosition::VECCALC> x0TruncatedBuf;
    TBuf<QuePosition::VECCALC> x1TruncatedBuf;
    TBuf<QuePosition::VECCALC> sigmoidX0Buf;
    TBuf<QuePosition::VECCALC> siluX0Buf;
    TBuf<QuePosition::VECCALC> siluGradX0Buf;
    TBuf<QuePosition::VECCALC> gradY0Buf;
    TBuf<QuePosition::VECCALC> tmpBuf;
    
    GlobalTensor<T> gradYGm;
    GlobalTensor<T> xGm;
    GlobalTensor<float> topkWeightGm;
    GlobalTensor<T> yOriginGm;
    GlobalTensor<int64_t> groupIndexGm;
    GlobalTensor<T> gradXGm;
    GlobalTensor<float> gradWeightGm;
    
    uint32_t blockIdx = 0;
    uint32_t totalTokens = 0;
    uint32_t dimH = 0;
    uint32_t dim2H = 0;
    uint32_t truncValue = 0;
    uint32_t tileTokens = 0;
    uint32_t tileH = 0;
    uint32_t numHTiles = 0;
    uint32_t tokensPerCore = 0;
    uint32_t tokenStart = 0;
    uint32_t hasTopkWeight = 0;
    uint32_t hasYOrigin = 0;
    uint32_t hasGroupIndex = 0;
    uint32_t hasClamp = 0;
    float clampValue = 0.0f;
    
    uint32_t tileLength = 0;
    uint32_t tileDataSize = 0;
};

}

#endif // SWIGLU_GROUP_QUANT_GRAD_H