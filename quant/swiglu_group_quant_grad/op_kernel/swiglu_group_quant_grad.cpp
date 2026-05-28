/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "swiglu_group_quant_grad.h"
#include "swiglu_group_quant_grad_tiling.h"

namespace SwigluGroupQuantGrad {
using namespace AscendC;

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::ParseTilingData(const SwigluGroupQuantGradTilingData *tiling)
{
    blockIdx = GetBlockIdx();
    totalTokens = tiling->totalTokens;
    dimH = tiling->dimH;
    dim2H = tiling->dim2H;
    truncValue = tiling->truncValue;
    tileTokens = tiling->tileTokens;
    tileH = tiling->tileH;
    numHTiles = tiling->numHTiles;
    tokensPerCore = tiling->tokensPerCore;
    hasTopkWeight = tiling->hasTopkWeight;
    hasYOrigin = tiling->hasYOrigin;
    hasGroupIndex = tiling->hasGroupIndex;
    hasClamp = tiling->hasClamp;
    clampValue = tiling->clampValue;
    
    tokenStart = blockIdx * tokensPerCore;
    
    tileLength = tileTokens * tileH;
    tileDataSize = tileLength * sizeof(float);
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::InitBuffer()
{
    pipe.InitBuffer(gradYQueue, BUFFER_NUM, tileDataSize);
    pipe.InitBuffer(xQueue, BUFFER_NUM, tileDataSize * SPLIT_NUM);
    
    pipe.InitBuffer(x0Buf, tileDataSize);
    pipe.InitBuffer(x1Buf, tileDataSize);
    pipe.InitBuffer(sigmoidX0Buf, tileDataSize);
    pipe.InitBuffer(siluX0Buf, tileDataSize);
    pipe.InitBuffer(siluGradX0Buf, tileDataSize);
    pipe.InitBuffer(gradY0Buf, tileDataSize);
    pipe.InitBuffer(tmpBuf, tileDataSize);
    
    if (hasTopkWeight) {
        pipe.InitBuffer(topkWeightQueue, 1, tileTokens * sizeof(float));
        pipe.InitBuffer(yOriginQueue, 1, tileDataSize);
        pipe.InitBuffer(gradWeightQueue, 1, tileTokens * sizeof(float));
    }
    
    pipe.InitBuffer(gradX0Queue, 1, tileDataSize);
    pipe.InitBuffer(gradX1Queue, 1, tileDataSize);
    
    if (hasClamp) {
        pipe.InitBuffer(x0TruncatedBuf, tileDataSize);
        pipe.InitBuffer(x1TruncatedBuf, tileDataSize);
    }
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::Init(GM_ADDR gradY, GM_ADDR x, GM_ADDR topkWeight,
                                                     GM_ADDR yOrigin, GM_ADDR groupIndex, GM_ADDR gradX,
                                                     GM_ADDR gradWeight, GM_ADDR workspace,
                                                     const SwigluGroupQuantGradTilingData *tiling)
{
    ParseTilingData(tiling);
    
    gradYGm.SetGlobalBuffer((__gm__ T *)gradY, totalTokens * dimH);
    xGm.SetGlobalBuffer((__gm__ T *)x, totalTokens * dim2H);
    gradXGm.SetGlobalBuffer((__gm__ T *)gradX, totalTokens * dim2H);
    
    if (hasTopkWeight) {
        topkWeightGm.SetGlobalBuffer((__gm__ float *)topkWeight, totalTokens);
        gradWeightGm.SetGlobalBuffer((__gm__ float *)gradWeight, totalTokens);
    }
    
    if (hasYOrigin) {
        yOriginGm.SetGlobalBuffer((__gm__ T *)yOrigin, totalTokens * dimH);
    }
    
    if (hasGroupIndex) {
        groupIndexGm.SetGlobalBuffer((__gm__ int64_t *)groupIndex, tiling->groupNum);
    }
    
    InitBuffer();
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::CopyInGradY(uint32_t tokenIdx, uint32_t hTileIdx)
{
    LocalTensor<float> gradYLocal = gradYQueue.AllocTensor<float>();
    
    uint32_t gmOffset = (tokenIdx * dimH + hTileIdx * tileH) * sizeof(T);
    uint32_t copySize = tileTokens * tileH;
    
    DataCopy(gradYLocal, gradYGm[gmOffset], copySize);
    Cast(gradYLocal, gradYLocal, RoundMode::CAST_NONE, copySize);
    
    gradYQueue.EnQue(gradYLocal);
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::CopyInX(uint32_t tokenIdx, uint32_t hTileIdx)
{
    LocalTensor<float> xLocal = xQueue.AllocTensor<float>();
    
    uint32_t gmOffset = (tokenIdx * dim2H + hTileIdx * tileH * SPLIT_NUM) * sizeof(T);
    uint32_t copySize = tileTokens * tileH * SPLIT_NUM;
    
    DataCopy(xLocal, xGm[gmOffset], copySize);
    Cast(xLocal, xLocal, RoundMode::CAST_NONE, copySize);
    
    xQueue.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::ComputeSiLUGrad(uint32_t computeSize)
{
    LocalTensor<float> x0Local = x0Buf.Get<float>();
    LocalTensor<float> sigmoidX0Local = sigmoidX0Buf.Get<float>();
    LocalTensor<float> siluX0Local = siluX0Buf.Get<float>();
    LocalTensor<float> siluGradX0Local = siluGradX0Buf.Get<float>();
    LocalTensor<float> tmpLocal = tmpBuf.Get<float>();
    
    Exp(tmpLocal, x0Local, computeSize);
    Adds(tmpLocal, tmpLocal, 1.0f, computeSize);
    Div(sigmoidX0Local, (float)1.0, tmpLocal, computeSize);
    
    Mul(siluX0Local, x0Local, sigmoidX0Local, computeSize);
    
    Subs(tmpLocal, (float)1.0, sigmoidX0Local, computeSize);
    Mul(tmpLocal, tmpLocal, x0Local, computeSize);
    Adds(tmpLocal, tmpLocal, 1.0f, computeSize);
    Mul(siluGradX0Local, sigmoidX0Local, tmpLocal, computeSize);
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::ComputeGradX(uint32_t computeSize)
{
    LocalTensor<float> gradY0Local = gradY0Buf.Get<float>();
    LocalTensor<float> x1Local = x1Buf.Get<float>();
    LocalTensor<float> siluGradX0Local = siluGradX0Buf.Get<float>();
    LocalTensor<float> siluX0Local = siluX0Buf.Get<float>();
    LocalTensor<float> gradX0Local = gradX0Queue.AllocTensor<float>();
    LocalTensor<float> gradX1Local = gradX1Queue.AllocTensor<float>();
    
    Mul(gradX0Local, gradY0Local, x1Local, computeSize);
    Mul(gradX0Local, gradX0Local, siluGradX0Local, computeSize);
    
    Mul(gradX1Local, gradY0Local, siluX0Local, computeSize);
    
    gradX0Queue.EnQue(gradX0Local);
    gradX1Queue.EnQue(gradX1Local);
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::ApplyClampMask(uint32_t computeSize)
{
    if (!hasClamp) {
        return;
    }
    
    LocalTensor<float> x0TruncatedLocal = x0TruncatedBuf.Get<float>();
    LocalTensor<float> x1TruncatedLocal = x1TruncatedBuf.Get<float>();
    LocalTensor<float> gradX0Local = gradX0Queue.DeQue<float>();
    LocalTensor<float> gradX1Local = gradX1Queue.DeQue<float>();
    LocalTensor<uint8_t> maskX0Local = tmpBuf.Get<uint8_t>();
    LocalTensor<uint8_t> maskX1LeftLocal = tmpBuf.Get<uint8_t>();
    LocalTensor<uint8_t> maskX1RightLocal = tmpBuf.Get<uint8_t>();
    LocalTensor<uint8_t> maskX1Local = tmpBuf.Get<uint8_t>();
    
    Compare(maskX0Local, x0TruncatedLocal, clampValue, CMPMODE::LT, computeSize);
    
    Compare(maskX1LeftLocal, x1TruncatedLocal, -clampValue, CMPMODE::GT, computeSize);
    Compare(maskX1RightLocal, x1TruncatedLocal, clampValue, CMPMODE::LT, computeSize);
    And(maskX1Local, maskX1LeftLocal, maskX1RightLocal, computeSize);
    
    Cast(maskX0Local, maskX0Local, RoundMode::CAST_NONE, computeSize);
    Cast(maskX1Local, maskX1Local, RoundMode::CAST_NONE, computeSize);
    
    Mul(gradX0Local, gradX0Local, maskX0Local, computeSize);
    Mul(gradX1Local, gradX1Local, maskX1Local, computeSize);
    
    gradX0Queue.EnQue(gradX0Local);
    gradX1Queue.EnQue(gradX1Local);
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::CopyOutGradX(uint32_t tokenIdx, uint32_t hTileIdx)
{
    LocalTensor<float> gradX0Local = gradX0Queue.DeQue<float>();
    LocalTensor<float> gradX1Local = gradX1Queue.DeQue<float>();
    LocalTensor<T> gradXOutLocal = gradX0Local.ReinterpretCast<T>();
    
    Cast(gradX0Local, gradX0Local, RoundMode::CAST_RINT, tileLength);
    Cast(gradX1Local, gradX1Local, RoundMode::CAST_RINT, tileLength);
    
    uint32_t gmOffset0 = (tokenIdx * dim2H + hTileIdx * tileH) * sizeof(T);
    uint32_t gmOffset1 = (tokenIdx * dim2H + dimH + hTileIdx * tileH) * sizeof(T);
    
    DataCopy(gradXGm[gmOffset0], gradX0Local, tileLength);
    DataCopy(gradXGm[gmOffset1], gradX1Local, tileLength);
    
    gradX0Queue.FreeTensor(gradX0Local);
    gradX1Queue.FreeTensor(gradX1Local);
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::Process()
{
    if (blockIdx >= truncValue / tokensPerCore + (truncValue % tokensPerCore > 0 ? 1 : 0)) {
        return;
    }
    
    uint32_t tokenEnd = min(tokenStart + tokensPerCore, truncValue);
    uint32_t tokenIdx = tokenStart;
    
    while (tokenIdx < tokenEnd) {
        uint32_t currentTileTokens = min(tileTokens, tokenEnd - tokenIdx);
        
        for (uint32_t hTileIdx = 0; hTileIdx < numHTiles; hTileIdx++) {
            uint32_t currentTileH = (hTileIdx == numHTiles - 1) ? 
                (dimH - hTileIdx * tileH) : tileH;
            uint32_t computeSize = currentTileTokens * currentTileH;
            
            CopyInGradY(tokenIdx, hTileIdx);
            CopyInX(tokenIdx, hTileIdx);
            
            LocalTensor<float> gradYLocal = gradYQueue.DeQue<float>();
            LocalTensor<float> xLocal = xQueue.DeQue<float>();
            LocalTensor<float> x0Local = x0Buf.Get<float>();
            LocalTensor<float> x1Local = x1Buf.Get<float>();
            LocalTensor<float> gradY0Local = gradY0Buf.Get<float>();
            
            Copy(x0Local, xLocal, computeSize);
            Copy(x1Local, xLocal[computeSize], computeSize);
            
            if (hasClamp) {
                LocalTensor<float> x0TruncatedLocal = x0TruncatedBuf.Get<float>();
                LocalTensor<float> x1TruncatedLocal = x1TruncatedBuf.Get<float>();
                Copy(x0TruncatedLocal, x0Local, computeSize);
                Copy(x1TruncatedLocal, x1Local, computeSize);
                
                Mins(x0Local, x0Local, clampValue, computeSize);
                Maxs(x1Local, x1Local, -clampValue, computeSize);
                Mins(x1Local, x1Local, clampValue, computeSize);
            }
            
            ComputeSiLUGrad(computeSize);
            
            Copy(gradY0Local, gradYLocal, computeSize);
            
            if (hasTopkWeight) {
                LocalTensor<float> topkWeightLocal = topkWeightQueue.DeQue<float>();
                Mul(gradY0Local, gradY0Local, topkWeightLocal, computeSize);
                topkWeightQueue.FreeTensor(topkWeightLocal);
            }
            
            ComputeGradX(computeSize);
            
            if (hasClamp) {
                ApplyClampMask(computeSize);
            }
            
            CopyOutGradX(tokenIdx, hTileIdx);
            
            gradYQueue.FreeTensor(gradYLocal);
            xQueue.FreeTensor(xLocal);
        }
        
        tokenIdx += currentTileTokens;
    }
}

}

extern "C" __global__ __aicore__ void swiglu_group_quant_grad(GM_ADDR gradY, GM_ADDR x, GM_ADDR topkWeight,
                                                          GM_ADDR yOrigin, GM_ADDR groupIndex, GM_ADDR gradX,
                                                          GM_ADDR gradWeight, GM_ADDR workspace, GM_ADDR tiling)
{
    GM_ADDR tilingGm = tiling;
    GET_TILING_DATA_WITH_STRUCT(SwigluGroupQuantGradTilingData, tilingData, tilingGm);
    
    if (tilingData.tilingKey == 100) {
        SwigluGroupQuantGrad::SwigluGroupQuantGrad<half> op;
        op.Init(gradY, x, topkWeight, yOrigin, groupIndex, gradX, gradWeight, workspace, &tilingData);
        op.Process();
    } else if (tilingData.tilingKey == 200) {
        SwigluGroupQuantGrad::SwigluGroupQuantGrad<bfloat16_t> op;
        op.Init(gradY, x, topkWeight, yOrigin, groupIndex, gradX, gradWeight, workspace, &tilingData);
        op.Process();
    } else if (tilingData.tilingKey == 300) {
        SwigluGroupQuantGrad::SwigluGroupQuantGrad<float> op;
        op.Init(gradY, x, topkWeight, yOrigin, groupIndex, gradX, gradWeight, workspace, &tilingData);
        op.Process();
    }
}