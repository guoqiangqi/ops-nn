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
 * \file swiglu_group_quant_grad.cpp
 * \brief SwiGLU Group Dynamic Quant Backward kernel implementation
 */

#include "swiglu_group_quant_grad.h"

namespace SwigluGroupQuantGradOpt {
using namespace AscendC;

template <typename inType>
__aicore__ inline void SwigluGroupQuantGrad<inType>::Init(GM_ADDR gradYGm, GM_ADDR xGm, GM_ADDR topkWeightGm,
    GM_ADDR yOriginGm, GM_ADDR groupIndexGm, GM_ADDR gradXGm, GM_ADDR gradWeightGm, GM_ADDR workspace,
    const SwigluGroupQuantGradTilingData *__restrict tilingData)
{
    ParseTilingData(tilingData);
    InitParams();
    
    gradYGm_.SetGlobalBuffer((__gm__ inType *)gradYGm, tilingData_.totalTokens * tilingData_.dimH);
    xGm_.SetGlobalBuffer((__gm__ inType *)xGm, tilingData_.totalTokens * tilingData_.dim2H);
    gradXGm_.SetGlobalBuffer((__gm__ inType *)gradXGm, tilingData_.totalTokens * tilingData_.dim2H);
    
    if (tilingData_.hasTopkWeight) {
        topkWeightGm_.SetGlobalBuffer((__gm__ float *)topkWeightGm, tilingData_.totalTokens);
        gradWeightGm_.SetGlobalBuffer((__gm__ float *)gradWeightGm, tilingData_.totalTokens);
    }
    
    if (tilingData_.hasYOrigin) {
        yOriginGm_.SetGlobalBuffer((__gm__ inType *)yOriginGm, tilingData_.totalTokens * tilingData_.dimH);
    }
    
    InitBuffer();
}

template <typename inType>
__aicore__ inline void SwigluGroupQuantGrad<inType>::InitParams()
{
    coreIdx = static_cast<uint32_t>(GetBlockIdx());
    
    if (coreIdx < tilingData_.usedCoreNum) {
        tokensPerCoreLocal = tilingData_.tokensPerCore;
        tokenStartLocal = coreIdx * tokensPerCoreLocal;
        tileHLocal = tilingData_.tileH;
        numHTilesLocal = tilingData_.numHTiles;
        hDim = tilingData_.dimH;
    } else {
        tokensPerCoreLocal = 0;
        tokenStartLocal = tilingData_.truncValue;
    }
    
    tileLength = tilingData_.tileTokens * tileHLocal * sizeof(float);
    halfTileLength = tilingData_.tileTokens * tileHLocal * sizeof(float);
    outTileLength = tilingData_.tileTokens * tileHLocal * sizeof(inType);
}

template <typename inType>
__aicore__ inline void SwigluGroupQuantGrad<inType>::InitBuffer()
{
    pPipe->InitBuffer(gradYQueue_, DB_BUFFER_NUM, tileLength);
    pPipe->InitBuffer(xQueue_, DB_BUFFER_NUM, tileLength * SPLIT_NUM);
    pPipe->InitBuffer(gradX0Queue_, BUFFER_NUM, tileLength);
    pPipe->InitBuffer(gradX1Queue_, BUFFER_NUM, tileLength);
    
    if (tilingData_.hasTopkWeight) {
        pPipe->InitBuffer(topkQueue_, BUFFER_NUM, tilingData_.tileTokens * sizeof(float));
        pPipe->InitBuffer(yOriginQueue_, BUFFER_NUM, tileLength);
        pPipe->InitBuffer(gradWeightQueue_, BUFFER_NUM, tilingData_.tileTokens * sizeof(float));
    }
    
    pPipe->InitBuffer(x0Buf_, tileLength);
    pPipe->InitBuffer(x1Buf_, tileLength);
    pPipe->InitBuffer(sigmoidX0Buf_, tileLength);
    pPipe->InitBuffer(siluX0Buf_, tileLength);
    pPipe->InitBuffer(siluGradX0Buf_, tileLength);
    pPipe->InitBuffer(gradY0Buf_, tileLength);
    pPipe->InitBuffer(tmpBuf_, tileLength);
    
    if (tilingData_.hasClamp) {
        pPipe->InitBuffer(x0TruncatedBuf_, tileLength);
        pPipe->InitBuffer(x1TruncatedBuf_, tileLength);
    }
}

template <typename inType>
__aicore__ inline void SwigluGroupQuantGrad<inType>::Process()
{
    if (coreIdx >= tilingData_.usedCoreNum) {
        return;
    }
    
    uint32_t tokenEnd = std::min(tokenStartLocal + tokensPerCoreLocal, tilingData_.truncValue);
    uint32_t tokenIter = tokenStartLocal;
    
    while (tokenIter < tokenEnd) {
        uint32_t tileTokensLocal = std::min(tilingData_.tileTokens, tokenEnd - tokenIter);
        
        for (uint32_t hTileIdx = 0; hTileIdx < numHTilesLocal; hTileIdx++) {
            uint32_t hOffset = hTileIdx * tileHLocal;
            uint32_t tileHLocalCompute = (hTileIdx == numHTilesLocal - 1) ? 
                (hDim - hOffset) : tileHLocal;
            
            CopyInGradY(tokenIter, hOffset, tileTokensLocal, tileHLocalCompute);
            CopyInX(tokenIter, hOffset, tileTokensLocal, tileHLocalCompute);
            
            LocalTensor<float> gradYLocal = gradYQueue_.DeQue<float>();
            LocalTensor<float> xLocal = xQueue_.DeQue<float>();
            
            LocalTensor<float> x0Local = x0Buf_.Get<float>();
            LocalTensor<float> x1Local = x1Buf_.Get<float>();
            LocalTensor<float> sigmoidX0Local = sigmoidX0Buf_.Get<float>();
            LocalTensor<float> siluGradX0Local = siluGradX0Buf_.Get<float>();
            LocalTensor<float> siluX0Local = siluX0Buf_.Get<float>();
            LocalTensor<float> gradY0Local = gradY0Buf_.Get<float>();
            
            uint32_t computeSize = tileTokensLocal * tileHLocalCompute;
            
            Cast(x0Local, xLocal[0], RoundMode::CAST_NONE, computeSize);
            Cast(x1Local, xLocal[computeSize], RoundMode::CAST_NONE, computeSize);
            
            if (tilingData_.hasClamp) {
                LocalTensor<float> x0TruncatedLocal = x0TruncatedBuf_.Get<float>();
                LocalTensor<float> x1TruncatedLocal = x1TruncatedBuf_.Get<float>();
                Copy(x0TruncatedLocal, x0Local, computeSize);
                Copy(x1TruncatedLocal, x1Local, computeSize);
                
                Mins(x0Local, x0Local, tilingData_.clampValue, computeSize);
                Maxs(x1Local, x1Local, -tilingData_.clampValue, computeSize);
                Mins(x1Local, x1Local, tilingData_.clampValue, computeSize);
            }
            
            ComputeSiLUGrad(x0Local, sigmoidX0Local, siluGradX0Local, computeSize);
            
            Cast(gradY0Local, gradYLocal, RoundMode::CAST_NONE, computeSize);
            
            if (tilingData_.hasTopkWeight) {
                LocalTensor<float> topkLocal = topkQueue_.DeQue<float>();
                Mul(gradY0Local, gradY0Local, topkLocal, computeSize);
            }
            
            LocalTensor<float> gradX0Local = gradX0Queue_.AllocTensor<float>();
            LocalTensor<float> gradX1Local = gradX1Queue_.AllocTensor<float>();
            
            ComputeGradX(gradY0Local, x1Local, siluGradX0Local, gradX0Local, siluX0Local, gradX1Local, computeSize);
            
            if (tilingData_.hasClamp) {
                LocalTensor<float> x0TruncatedLocal = x0TruncatedBuf_.Get<float>();
                LocalTensor<float> x1TruncatedLocal = x1TruncatedBuf_.Get<float>();
                ApplyClampMask(x0TruncatedLocal, x1TruncatedLocal, gradX0Local, gradX1Local, computeSize);
            }
            
            gradX0Queue_.EnQue(gradX0Local);
            gradX1Queue_.EnQue(gradX1Local);
            
            CopyOutGradX(tokenIter, hOffset, tileTokensLocal, tileHLocalCompute);
            
            gradYQueue_.FreeTensor(gradYLocal);
            xQueue_.FreeTensor(xLocal);
        }
        
        if (tilingData_.hasTopkWeight) {
            CopyOutGradWeight(tokenIter, tileTokensLocal);
        }
        
        tokenIter += tileTokensLocal;
    }
}

template <typename inType>
__aicore__ inline void SwigluGroupQuantGrad<inType>::ComputeSiLUGrad(LocalTensor<float> &x0Local,
    LocalTensor<float> &sigmoidX0Local, LocalTensor<float> &siluGradX0Local, uint32_t computeSize)
{
    LocalTensor<float> tmpLocal = tmpBuf_.Get<float>();
    
    Exp(tmpLocal, x0Local, computeSize);
    Adds(tmpLocal, tmpLocal, 1.0, computeSize);
    Div(sigmoidX0Local, 1.0, tmpLocal, computeSize);
    
    Mul(siluX0Buf_.Get<float>(), x0Local, sigmoidX0Local, computeSize);
    
    Subs(tmpLocal, 1.0, sigmoidX0Local, computeSize);
    Mul(tmpLocal, tmpLocal, x0Local, computeSize);
    Adds(tmpLocal, tmpLocal, 1.0, computeSize);
    Mul(siluGradX0Local, sigmoidX0Local, tmpLocal, computeSize);
}

template <typename inType>
__aicore__ inline void SwigluGroupQuantGrad<inType>::ComputeGradX(LocalTensor<float> &gradY0Local,
    LocalTensor<float> &x1Local, LocalTensor<float> &siluGradX0Local, LocalTensor<float> &gradX0Local,
    LocalTensor<float> &siluX0Local, LocalTensor<float> &gradX1Local, uint32_t computeSize)
{
    LocalTensor<float> siluX0Local_ = siluX0Buf_.Get<float>();
    
    Mul(gradX0Local, gradY0Local, x1Local, computeSize);
    Mul(gradX0Local, gradX0Local, siluGradX0Local, computeSize);
    
    Mul(gradX1Local, gradY0Local, siluX0Local_, computeSize);
}

template <typename inType>
__aicore__ inline void SwigluGroupQuantGrad<inType>::ApplyClampMask(LocalTensor<float> &x0TruncatedLocal,
    LocalTensor<float> &x1TruncatedLocal, LocalTensor<float> &gradX0Local, LocalTensor<float> &gradX1Local,
    uint32_t computeSize)
{
    LocalTensor<uint8_t> maskX0Local = tmpBuf_.Get<uint8_t>();
    LocalTensor<uint8_t> maskX1LeftLocal = tmpBuf_.Get<uint8_t>();
    LocalTensor<uint8_t> maskX1RightLocal = tmpBuf_.Get<uint8_t>();
    LocalTensor<uint8_t> maskX1Local = tmpBuf_.Get<uint8_t>();
    
    Compare(maskX0Local, x0TruncatedLocal, tilingData_.clampValue, CMP_MODE::LT, computeSize);
    
    Compare(maskX1LeftLocal, x1TruncatedLocal, -tilingData_.clampValue, CMP_MODE::GT, computeSize);
    Compare(maskX1RightLocal, x1TruncatedLocal, tilingData_.clampValue, CMP_MODE::LT, computeSize);
    And(maskX1Local, maskX1LeftLocal, maskX1RightLocal, computeSize);
    
    LocalTensor<float> maskX0Float = maskX0Local.ReinterpretCast<float>();
    LocalTensor<float> maskX1Float = maskX1Local.ReinterpretCast<float>();
    
    Mul(gradX0Local, gradX0Local, maskX0Float, computeSize);
    Mul(gradX1Local, gradX1Local, maskX1Float, computeSize);
}

}

extern "C" __global__ __aicore__ void swiglu_group_quant_grad(GM_ADDR gradYGm, GM_ADDR xGm, GM_ADDR topkWeightGm,
    GM_ADDR yOriginGm, GM_ADDR groupIndexGm, GM_ADDR gradXGm, GM_ADDR gradWeightGm, GM_ADDR workspace, GM_ADDR tilingGm)
{
    GM_ADDR tiling = tilingGm;
    GET_TILING_DATA(SwigluGroupQuantGradTilingData, tilingDataIn, tiling);
    const SwigluGroupQuantGradTilingData *__restrict tilingData = &tilingDataIn;
    
    TPipe pipe;
    SwigluGroupQuantGradOpt::SwigluGroupQuantGrad<half> op(&pipe);
    
    if (tilingData->tilingKey == 100) {
        SwigluGroupQuantGradOpt::SwigluGroupQuantGrad<half> opHalf(&pipe);
        opHalf.Init(gradYGm, xGm, topkWeightGm, yOriginGm, groupIndexGm, gradXGm, gradWeightGm, workspace, tilingData);
        opHalf.Process();
    } else if (tilingData->tilingKey == 200) {
        SwigluGroupQuantGradOpt::SwigluGroupQuantGrad<bfloat16_t> opBf16(&pipe);
        opBf16.Init(gradYGm, xGm, topkWeightGm, yOriginGm, groupIndexGm, gradXGm, gradWeightGm, workspace, tilingData);
        opBf16.Process();
    } else if (tilingData->tilingKey == 300) {
        SwigluGroupQuantGradOpt::SwigluGroupQuantGrad<float> opFp32(&pipe);
        opFp32.Init(gradYGm, xGm, topkWeightGm, yOriginGm, groupIndexGm, gradXGm, gradWeightGm, workspace, tilingData);
        opFp32.Process();
    }
}