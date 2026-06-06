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

namespace SwigluGroupQuantGradOp {
using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t SPLIT_NUM = 2;
constexpr uint32_t BLOCK_SIZE = 32;
constexpr uint32_t ALIGN_NUM = 8;

template <typename T>
class SwigluGroupQuantGrad {
public:
    __aicore__ inline SwigluGroupQuantGrad() {}
    
    __aicore__ inline void Init(GM_ADDR gradY, GM_ADDR x, GM_ADDR weight, GM_ADDR yOrigin,
                                GM_ADDR groupIndex, GM_ADDR gradX, GM_ADDR gradWeight,
                                GM_ADDR workspace, GM_ADDR tiling);
    
    __aicore__ inline void Process();

private:
    __aicore__ inline void ParseTilingData(GM_ADDR tiling);
    __aicore__ inline void InitBuffer();
    
    __aicore__ inline void CopyInGradY(uint32_t tokenIdx, uint32_t hTileIdx, uint32_t computeSize);
    __aicore__ inline void CopyInX(uint32_t tokenIdx, uint32_t hTileIdx, uint32_t actualTokens, uint32_t currentTileH);
    __aicore__ inline void CopyInTopkWeight(uint32_t tokenIdx, uint32_t currentTileTokens);
    __aicore__ inline void CopyInYOrigin(uint32_t tokenIdx, uint32_t hTileIdx, uint32_t computeSize);
    
    __aicore__ inline void ClampX(uint32_t computeSize);
    __aicore__ inline void ComputeSiLUGrad(uint32_t computeSize);
    __aicore__ inline void ComputeGradX(uint32_t computeSize);
    __aicore__ inline void ApplyClampMask(uint32_t computeSize);
    __aicore__ inline void AccumulateGradWeight(uint32_t currentTileTokens, uint32_t currentTileH, uint32_t hIdx);
    __aicore__ inline void UpdateGradY(LocalTensor<float>& weightLocal, uint32_t currentTileTokens, uint32_t currentTileH);
    __aicore__ inline void CopyOutGradWeight(uint32_t tokenIdx, uint32_t currentTileTokens);
    __aicore__ inline void CopyOutGradX(uint32_t tokenIdx, uint32_t hTileIdx, uint32_t currentTileTokens, uint32_t currentTileH);
    __aicore__ inline void ZeroOutTrunc();

    __aicore__ inline void ProcessTile(LocalTensor<float>& weightLocal, uint32_t tokenIdx, uint32_t hTileIdx, uint32_t currentTileTokens, uint32_t currentTileH);
    
    __aicore__ inline uint32_t CeilDiv(uint32_t x, uint32_t y);
    __aicore__ inline uint32_t AlignUp(uint32_t num, uint32_t div);
    __aicore__ inline uint32_t AlignDown(uint32_t num, uint32_t div);

    TPipe pipe;
    
    TQue<QuePosition::VECIN, BUFFER_NUM> gradYQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> xQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> weightQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> yOriginQueue;
    TQue<QuePosition::VECOUT, 1> gradX0Queue;
    TQue<QuePosition::VECOUT, 1> gradX1Queue;
    TQue<QuePosition::VECOUT, 1> gradWeightQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> zeroQueue;
    
    TBuf<QuePosition::VECCALC> x0Buf;
    TBuf<QuePosition::VECCALC> x1Buf;
    TBuf<QuePosition::VECCALC> x0TruncatedBuf;
    TBuf<QuePosition::VECCALC> x1TruncatedBuf;
    TBuf<QuePosition::VECCALC> sigmoidX0Buf;
    TBuf<QuePosition::VECCALC> siluX0Buf;
    TBuf<QuePosition::VECCALC> siluGradX0Buf;
    TBuf<QuePosition::VECCALC> gradY0Buf;
    TBuf<QuePosition::VECCALC> tmpBuf;
    TBuf<QuePosition::VECCALC> maskX0Buf;
    TBuf<QuePosition::VECCALC> maskX1LeftBuf;
    TBuf<QuePosition::VECCALC> maskX1RightBuf;
    TBuf<QuePosition::VECCALC> maskX1Buf;
    TBuf<QuePosition::VECCALC> gradWeightAccumBuf;
    TBuf<QuePosition::VECCALC> yOriginBuf;
    // TBuf<QuePosition::VECCALC> zeroOutBuf;
    
    GlobalTensor<T> gradYGm;
    GlobalTensor<T> xGm;
    GlobalTensor<float> weightGm;
    GlobalTensor<T> yOriginGm;
    GlobalTensor<int64_t> groupIndexGm;
    GlobalTensor<T> gradXGm;
    GlobalTensor<float> gradWeightGm;
    
    uint32_t blockIdx = 0;
    uint32_t totalTokens = 0;
    uint32_t dimH = 0;
    uint32_t dim2H = 0;
    uint32_t groupNum = 0;
    uint32_t truncValue = 0;
    uint32_t tileTokens = 0;
    uint32_t tileH = 0;
    uint32_t numHTiles = 0;
    uint32_t usedCoreNum = 0;
    uint32_t tokensPerCore = 0;
    uint32_t tokenStart = 0;
    uint32_t hasWeight = 0;
    uint32_t hasYOrigin = 0;
    uint32_t hasGroupIndex = 0;
    uint32_t hasClampLimit = 0;
    float clampLimit = 0.0f;
    
    uint32_t tileLength = 0;
    uint32_t tileDataSize = 0;
};

template <typename T>
__aicore__ inline uint32_t SwigluGroupQuantGrad<T>::CeilDiv(uint32_t x, uint32_t y)
{
    return y == 0 ? 0 : (x + y - 1) / y;
}

template <typename T>
__aicore__ inline uint32_t SwigluGroupQuantGrad<T>::AlignUp(uint32_t num, uint32_t div)
{
    return (div == 0) ? 0 : (num + div - 1) / div * div;
}

template <typename T>
__aicore__ inline uint32_t SwigluGroupQuantGrad<T>::AlignDown(uint32_t num, uint32_t div)
{
    return (div == 0) ? 0 : num / div * div;
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::ParseTilingData(GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(SwigluGroupQuantGradTilingData, tilingData, tiling);
    
    blockIdx = GetBlockIdx();
    totalTokens = tilingData.totalTokens;
    dimH = tilingData.dimH;
    dim2H = tilingData.dim2H;
    groupNum = tilingData.groupNum;
    truncValue = tilingData.truncValue;
    tileTokens = tilingData.tileTokens;
    tileH = tilingData.tileH;
    numHTiles = tilingData.numHTiles;
    usedCoreNum = tilingData.usedCoreNum;
    tokensPerCore = tilingData.tokensPerCore;
    hasWeight = tilingData.hasWeight;
    hasYOrigin = tilingData.hasYOrigin;
    hasGroupIndex = tilingData.hasGroupIndex;
    hasClampLimit = tilingData.hasClampLimit;
    clampLimit = tilingData.clampLimit;
    
    tokenStart = blockIdx * tokensPerCore;
    
    tileLength = tileTokens * tileH;
    tileDataSize = tileLength * sizeof(float);

    AscendC::printf("ParseTilingData blockIdx %d totalTokens %d dimH %d dim2H %d groupNum %d truncValue %d tileTokens %d tileH %d numHTiles %d usedCoreNum %d tokensPerCore %d hasWeight %d hasYOrigin %d hasGroupIndex %d hasClampLimit %d clampLimit %f.\n",
    blockIdx, totalTokens, dimH, dim2H, groupNum, truncValue, tileTokens, tileH, numHTiles, usedCoreNum, tokensPerCore, hasWeight, hasYOrigin, hasGroupIndex, hasClampLimit, clampLimit);
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::InitBuffer()
{
    pipe.InitBuffer(gradYQueue, BUFFER_NUM, tileTokens * tileH * sizeof(float));
    pipe.InitBuffer(xQueue, BUFFER_NUM, tileTokens * tileH * SPLIT_NUM * sizeof(float));
    
    pipe.InitBuffer(x0Buf, tileDataSize);
    pipe.InitBuffer(x1Buf, tileDataSize);
    pipe.InitBuffer(sigmoidX0Buf, tileDataSize);
    pipe.InitBuffer(siluX0Buf, tileDataSize);
    pipe.InitBuffer(siluGradX0Buf, tileDataSize);
    pipe.InitBuffer(gradY0Buf, tileDataSize);
    pipe.InitBuffer(tmpBuf, tileDataSize);
    
    if (hasWeight) {
        pipe.InitBuffer(weightQueue, BUFFER_NUM, tileTokens * sizeof(float));
        pipe.InitBuffer(yOriginQueue, BUFFER_NUM, tileDataSize);
        pipe.InitBuffer(yOriginBuf, tileDataSize);
        pipe.InitBuffer(gradWeightQueue, 1, tileTokens * sizeof(float));
        pipe.InitBuffer(gradWeightAccumBuf, tileDataSize);
    }
    
    pipe.InitBuffer(gradX0Queue, 1, tileDataSize);
    pipe.InitBuffer(gradX1Queue, 1, tileDataSize);
    
    // uint32_t zeroOutBufSize = AlignUp(dim2H, ALIGN_NUM) * sizeof(T);
    // if (zeroOutBufSize < tileDataSize) {
    //     zeroOutBufSize = tileDataSize;
    // }
    // pipe.InitBuffer(zeroOutBuf, zeroOutBufSize);

    if (truncValue < totalTokens) {
        uint32_t zeroOutBufSize = (AlignUp(dim2H, ALIGN_NUM) + ALIGN_NUM) * sizeof(float);
        pipe.InitBuffer(zeroQueue, BUFFER_NUM, zeroOutBufSize);
    }
    
    if (hasClampLimit) {
        pipe.InitBuffer(x0TruncatedBuf, tileDataSize);
        pipe.InitBuffer(x1TruncatedBuf, tileDataSize);
        pipe.InitBuffer(maskX0Buf, tileDataSize);
        pipe.InitBuffer(maskX1LeftBuf, tileDataSize);
        pipe.InitBuffer(maskX1RightBuf, tileDataSize);
        pipe.InitBuffer(maskX1Buf, tileDataSize);
    }
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::Init(GM_ADDR gradY, GM_ADDR x, GM_ADDR weight,
                                                     GM_ADDR yOrigin, GM_ADDR groupIndex, GM_ADDR gradX,
                                                     GM_ADDR gradWeight, GM_ADDR workspace, GM_ADDR tiling)
{
    if ASCEND_IS_AIC {
        return;
    }

    if (blockIdx > 0) {
        return;
    }
    AscendC::printf("Enter swiglu_group_quant_grad kernel Init.\n");
    ParseTilingData(tiling);
    
    gradYGm.SetGlobalBuffer((__gm__ T *)gradY, totalTokens * dimH);
    xGm.SetGlobalBuffer((__gm__ T *)x, totalTokens * dim2H);
    gradXGm.SetGlobalBuffer((__gm__ T *)gradX, totalTokens * dim2H);
    
    if (hasWeight) {
        weightGm.SetGlobalBuffer((__gm__ float *)weight, totalTokens);
        gradWeightGm.SetGlobalBuffer((__gm__ float *)gradWeight, totalTokens);
    }
    
    if (hasYOrigin) {
        yOriginGm.SetGlobalBuffer((__gm__ T *)yOrigin, totalTokens * dimH);
    }
    
    if (hasGroupIndex) {
        groupIndexGm.SetGlobalBuffer((__gm__ int64_t *)groupIndex, groupNum);
    }
    
    InitBuffer();
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::CopyInGradY(uint32_t tokenIdx, uint32_t hTileIdx, uint32_t computeSize)
{
    LocalTensor<T> gradYTmpLocal = gradYQueue.AllocTensor<T>();
    uint32_t gmOffset = tokenIdx * dimH + hTileIdx * tileH;
    
    DataCopyParams gradYCopyParams;
    gradYCopyParams.blockCount = 1;
    gradYCopyParams.blockLen = computeSize * sizeof(T);
    gradYCopyParams.srcStride = 0;
    gradYCopyParams.dstStride = 0;
    DataCopyPadParams padParams{false, 0, 0, 0};
    DataCopyPad(gradYTmpLocal, gradYGm[gmOffset], gradYCopyParams, padParams);
    // AscendC::DumpTensor(gradYTmpLocal, 0, computeSize);

    if constexpr (std::is_same_v<T, float>) {
        gradYQueue.EnQue<T>(gradYTmpLocal);
    } else {
        gradYQueue.EnQue<T>(gradYTmpLocal);
        gradYTmpLocal = gradYQueue.DeQue<T>();
        LocalTensor<float> gradYLocal = gradYTmpLocal.template ReinterpretCast<float>();
        Cast(gradYLocal, gradYTmpLocal, RoundMode::CAST_NONE, computeSize);
        // AscendC::DumpTensor(gradYLocal, 1, computeSize);
        gradYQueue.EnQue<float>(gradYLocal);
    }

    LocalTensor<float> gradYLocal = gradYQueue.DeQue<float>();
    LocalTensor<float> gradY0Local = gradY0Buf.Get<float>();
    Copy(gradY0Local, gradYLocal, computeSize);
    PipeBarrier<PIPE_V>();
    gradYQueue.FreeTensor(gradYLocal);
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::CopyInX(uint32_t tokenIdx, uint32_t hTileIdx, uint32_t currentTileTokens, uint32_t currentTileH)
{
    LocalTensor<float> xLocal = xQueue.AllocTensor<float>();
    uint32_t copySize = currentTileTokens * currentTileH;
    
    DataCopyParams copyParams;
    copyParams.blockCount = currentTileTokens;
    copyParams.blockLen = currentTileH * sizeof(T);
    copyParams.srcStride = (dim2H - currentTileH) * sizeof(T);
    copyParams.dstStride = 0;
    DataCopyPadParams padParams{false, 0, 0, 0};
    
    if constexpr (std::is_same_v<T, float>) {
        uint32_t x0GmOffset = tokenIdx * dim2H + hTileIdx * tileH;
        DataCopyPad(xLocal, xGm[x0GmOffset], copyParams, padParams); 
        uint32_t x1GmOffset = tokenIdx * dim2H + dimH + hTileIdx * tileH;
        DataCopyPad(xLocal[copySize], xGm[x1GmOffset], copyParams, padParams);
    } else {
        LocalTensor<T> x0TmpLocal = x0Buf.Get<T>();
        LocalTensor<T> x1TmpLocal = x1Buf.Get<T>();
        uint32_t x0GmOffset = tokenIdx * dim2H + hTileIdx * tileH;
        DataCopyPad(x0TmpLocal, xGm[x0GmOffset], copyParams, padParams);
        uint32_t x1GmOffset = tokenIdx * dim2H + dimH + hTileIdx * tileH;
        DataCopyPad(x1TmpLocal, xGm[x1GmOffset], copyParams, padParams);

        event_t mte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(mte2ToV);
        WaitFlag<HardEvent::MTE2_V>(mte2ToV);
        
        Cast(xLocal, x0TmpLocal, RoundMode::CAST_NONE, copySize);
        PipeBarrier<PIPE_V>();
        Cast(xLocal[copySize], x1TmpLocal, RoundMode::CAST_NONE, copySize);
        // AscendC::DumpTensor(xLocal, 1, copySize * SPLIT_NUM);
    }
    xQueue.EnQue<float>(xLocal);

    xLocal = xQueue.DeQue<float>();
    LocalTensor<float> x0Local = x0Buf.Get<float>();
    LocalTensor<float> x1Local = x1Buf.Get<float>();
    Copy(x0Local, xLocal, copySize);
    Copy(x1Local, xLocal[copySize], copySize);
    xQueue.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::ClampX(uint32_t computeSize)
{
    LocalTensor<float> x0TruncatedLocal = x0TruncatedBuf.Get<float>();
    LocalTensor<float> x1TruncatedLocal = x1TruncatedBuf.Get<float>();

    LocalTensor<float> x0Local = x0Buf.Get<float>();
    LocalTensor<float> x1Local = x1Buf.Get<float>();

    Copy(x0TruncatedLocal, x0Local, computeSize);
    Copy(x1TruncatedLocal, x1Local, computeSize);
    PipeBarrier<PIPE_V>();
    
    Mins(x0Local, x0Local, clampLimit, computeSize);
    PipeBarrier<PIPE_V>();
    Maxs(x1Local, x1Local, -clampLimit, computeSize);
    PipeBarrier<PIPE_V>();
    Mins(x1Local, x1Local, clampLimit, computeSize);
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::CopyInTopkWeight(uint32_t tokenIdx, uint32_t currentTileTokens)
{
    LocalTensor<float> weightLocal = weightQueue.AllocTensor<float>();
    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentTileTokens * sizeof(float);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPadParams padParams{false, 0, 0, 0};
    DataCopyPad(weightLocal, weightGm[tokenIdx], copyParams, padParams);
    weightQueue.EnQue(weightLocal);
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::CopyInYOrigin(uint32_t tokenIdx, uint32_t hTileIdx, uint32_t computeSize)
{
    LocalTensor<T> yOriginTmpLocal = yOriginQueue.AllocTensor<T>();
    uint32_t gmOffset = tokenIdx * dimH + hTileIdx * tileH;
    
    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = computeSize * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPadParams padParams{false, 0, 0, 0};
    DataCopyPad(yOriginTmpLocal, yOriginGm[gmOffset], copyParams, padParams);

    if constexpr (std::is_same_v<T, float>) {
        yOriginQueue.EnQue<T>(yOriginTmpLocal);
    } else {
        yOriginQueue.EnQue<T>(yOriginTmpLocal);
        yOriginTmpLocal = yOriginQueue.DeQue<T>();
        LocalTensor<float> yOriginLocal = yOriginTmpLocal.template ReinterpretCast<float>();
        Cast(yOriginLocal, yOriginTmpLocal, RoundMode::CAST_NONE, computeSize);
        yOriginQueue.EnQue<float>(yOriginLocal);
    }
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::ComputeSiLUGrad(uint32_t computeSize)
{
    LocalTensor<float> x0Local = x0Buf.Get<float>();
    LocalTensor<float> sigmoidX0Local = sigmoidX0Buf.Get<float>();
    LocalTensor<float> siluX0Local = siluX0Buf.Get<float>();
    LocalTensor<float> siluGradX0Local = siluGradX0Buf.Get<float>();
    LocalTensor<float> tmpLocal = tmpBuf.Get<float>();

    // AscendC::DumpTensor(x0Local, 1, computeSize);

    Exp(tmpLocal, x0Local, computeSize);
    PipeBarrier<PIPE_V>();
    Copy(sigmoidX0Local, tmpLocal, computeSize);
    PipeBarrier<PIPE_V>();
    Adds(tmpLocal, tmpLocal, 1.0f, computeSize);
    PipeBarrier<PIPE_V>();
    Div(sigmoidX0Local, sigmoidX0Local, tmpLocal, computeSize);
    PipeBarrier<PIPE_V>();
    
    Mul(siluX0Local, x0Local, sigmoidX0Local, computeSize);
    PipeBarrier<PIPE_V>();
    
    Subs(tmpLocal, (float)1.0, sigmoidX0Local, computeSize);
    PipeBarrier<PIPE_V>();
    Mul(tmpLocal, tmpLocal, x0Local, computeSize);
    PipeBarrier<PIPE_V>();
    Adds(tmpLocal, tmpLocal, 1.0f, computeSize);
    PipeBarrier<PIPE_V>();
    Mul(siluGradX0Local, sigmoidX0Local, tmpLocal, computeSize);
    PipeBarrier<PIPE_V>();

    // AscendC::DumpTensor(siluX0Local, 2, computeSize);
    // AscendC::DumpTensor(siluGradX0Local, 3, computeSize);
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
    PipeBarrier<PIPE_V>();
    Mul(gradX0Local, gradX0Local, siluGradX0Local, computeSize);
    PipeBarrier<PIPE_V>();
    
    Mul(gradX1Local, gradY0Local, siluX0Local, computeSize);
    PipeBarrier<PIPE_V>();
    
    // AscendC::DumpTensor(gradX0Local, 1, computeSize);
    // AscendC::DumpTensor(gradX1Local, 2, computeSize);
    gradX0Queue.EnQue(gradX0Local);
    gradX1Queue.EnQue(gradX1Local);
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::ApplyClampMask(uint32_t computeSize)
{
    LocalTensor<float> x0TruncatedLocal = x0TruncatedBuf.Get<float>();
    LocalTensor<float> x1TruncatedLocal = x1TruncatedBuf.Get<float>();
    LocalTensor<float> gradX0Local = gradX0Queue.DeQue<float>();
    LocalTensor<float> gradX1Local = gradX1Queue.DeQue<float>();
    LocalTensor<uint8_t> maskX0U8Local = maskX0Buf.Get<uint8_t>();
    LocalTensor<uint8_t> maskX1LeftU8Local = maskX1LeftBuf.Get<uint8_t>();
    LocalTensor<uint8_t> maskX1RightU8Local = maskX1RightBuf.Get<uint8_t>();
    LocalTensor<uint8_t> maskX1U8Local = maskX1Buf.Get<uint8_t>();
    LocalTensor<float> maskX0Local = maskX0Buf.Get<float>();
    LocalTensor<float> maskX1Local = maskX1Buf.Get<float>();
    
    CompareScalar(maskX0U8Local, x0TruncatedLocal, clampLimit, CMPMODE::LT, computeSize);
    PipeBarrier<PIPE_V>();
    
    CompareScalar(maskX1LeftU8Local, x1TruncatedLocal, -clampLimit, CMPMODE::GT, computeSize);
    PipeBarrier<PIPE_V>();
    CompareScalar(maskX1RightU8Local, x1TruncatedLocal, clampLimit, CMPMODE::LT, computeSize);
    PipeBarrier<PIPE_V>();
    And(maskX1U8Local, maskX1LeftU8Local, maskX1RightU8Local, computeSize);
    PipeBarrier<PIPE_V>();

    // AscendC::DumpTensor(x0TruncatedLocal, 1, computeSize);
    // AscendC::DumpTensor(x1TruncatedLocal, 2, computeSize);

    // AscendC::DumpTensor(maskX0U8Local, 3, computeSize);
    // AscendC::DumpTensor(maskX1U8Local, 4, computeSize);

    LocalTensor<float> onesTensor = tmpBuf.Get<float>();
    Duplicate(onesTensor, (float)1.0, computeSize);
    PipeBarrier<PIPE_V>();
    // for (uint32_t i = 0; i < CeilDiv(computeSize, (uint32_t)256); i++) {
    //     uint32_t currentCount = 256;
    //     if (i * 256 > computeSize) {
    //         currentCount = computeSize - i * 256;
    //     }
    //     Select(maskX0Local[i * 256], maskX0U8Local[i * 32], static_cast<float>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, currentCount);
    //     PipeBarrier<PIPE_V>();
    //     Select(maskX1Local[i * 256], maskX1U8Local[i * 32], static_cast<float>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, currentCount);
    //     PipeBarrier<PIPE_V>();
    // }

    Select(maskX0Local, maskX0U8Local, onesTensor, static_cast<float>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, computeSize);
    PipeBarrier<PIPE_V>();
    Select(maskX1Local, maskX1U8Local, onesTensor, static_cast<float>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, computeSize);
    PipeBarrier<PIPE_V>();

    // AscendC::DumpTensor(onesTensor, 5, computeSize);
    // AscendC::DumpTensor(maskX0Local, 6, computeSize);
    // AscendC::DumpTensor(maskX1Local, 7, computeSize);

    Mul(gradX0Local, gradX0Local, maskX0Local, computeSize);
    PipeBarrier<PIPE_V>();
    Mul(gradX1Local, gradX1Local, maskX1Local, computeSize);
    
    // AscendC::DumpTensor(gradX0Local, 8, computeSize);
    // AscendC::DumpTensor(gradX1Local, 9, computeSize);

    gradX0Queue.EnQue(gradX0Local);
    gradX1Queue.EnQue(gradX1Local);
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::AccumulateGradWeight(uint32_t currentTileTokens, uint32_t currentTileH, uint32_t hIdx)
{
    LocalTensor<float> yOriginLocal = yOriginQueue.DeQue<float>();
    LocalTensor<float> gradY0Local = gradY0Buf.Get<float>();
    LocalTensor<float> tmpLocal = tmpBuf.Get<float>();
    LocalTensor<float> gradWeightAccumLocal = gradWeightAccumBuf.Get<float>();
    
    uint32_t computeSize = currentTileTokens * currentTileH;
    
    Mul(tmpLocal, gradY0Local, yOriginLocal, computeSize);
    PipeBarrier<PIPE_V>();
    
    if (hIdx == 0) {
        Copy(gradWeightAccumLocal, tmpLocal, computeSize);
        PipeBarrier<PIPE_V>();
    } else {
        Add(gradWeightAccumLocal, gradWeightAccumLocal, tmpLocal, computeSize);
        PipeBarrier<PIPE_V>();
    }

    if (hIdx == numHTiles - 1) {
        for (uint32_t t = 0; t < currentTileTokens; t++) {
            ReduceSum<float>(gradWeightAccumLocal[t * currentTileH], gradWeightAccumLocal[t * currentTileH], tmpLocal, currentTileH);
            PipeBarrier<PIPE_V>();
        }
    }
    yOriginQueue.FreeTensor(yOriginLocal);
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::UpdateGradY(LocalTensor<float>& weightLocal, uint32_t currentTileTokens, uint32_t currentTileH)
{
    LocalTensor<float> gradY0Local = gradY0Buf.Get<float>();
    for (uint32_t t = 0; t < currentTileTokens; t++) {
        float weightVal = weightLocal.GetValue(t);
        Muls(gradY0Local[t * currentTileH], gradY0Local[t * currentTileH], weightVal, currentTileH);
    }
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::CopyOutGradWeight(uint32_t tokenIdx, uint32_t currentTileTokens)
{
    event_t vToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(vToMte3);
    WaitFlag<HardEvent::V_MTE3>(vToMte3);
    
    LocalTensor<float> gradWeightAccumLocal = gradWeightAccumBuf.Get<float>();
    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = 1 * sizeof(float);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    for (uint32_t t = 0; t < currentTileTokens; t++) {
        DataCopyPad(gradWeightGm[tokenIdx + t], gradWeightAccumLocal[t * tileH], copyParams);
    }
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::ZeroOutTrunc()
{
    if (truncValue >= totalTokens) {
        return;
    }
    
    uint32_t zeroTokenStart = truncValue + blockIdx;
    uint32_t zeroTokenStep = usedCoreNum;

    LocalTensor<T> zeroXLocal = zeroQueue.AllocTensor<T>();
    LocalTensor<float> zeroWeightLocal;
    if constexpr (std::is_same_v<T, float>) {
        zeroWeightLocal = zeroXLocal[dim2H];
    } else {
        LocalTensor<float> zeroXFloatLocal = zeroXLocal.template ReinterpretCast<float>();
        zeroWeightLocal = zeroXFloatLocal[dim2H];
    }
    Duplicate(zeroXLocal, (T)0, dim2H);
    Duplicate(zeroWeightLocal, (float)0.0, 1);
    zeroQueue.EnQue<T>(zeroXLocal);
    zeroXLocal = zeroQueue.DeQue<T>();
    for (uint32_t t = zeroTokenStart; t < totalTokens; t += zeroTokenStep) {
        DataCopyParams gradXCopyParams;
        gradXCopyParams.blockCount = 1;
        gradXCopyParams.blockLen = dim2H * sizeof(T);
        gradXCopyParams.srcStride = 0;
        gradXCopyParams.dstStride = 0;
        DataCopyPad(gradXGm[t * dim2H], zeroXLocal, gradXCopyParams);
        
        if (hasWeight) {
            DataCopyPad(gradWeightGm[t], zeroWeightLocal, {1, sizeof(float), 0, 0});
        }
    }
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::CopyOutGradX(uint32_t tokenIdx, uint32_t hTileIdx, uint32_t currentTileTokens, uint32_t currentTileH)
{
    LocalTensor<float> gradX0Local = gradX0Queue.DeQue<float>();
    LocalTensor<float> gradX1Local = gradX1Queue.DeQue<float>();
    
    uint32_t gmOffset0 = tokenIdx * dim2H + hTileIdx * tileH;
    uint32_t gmOffset1 = tokenIdx * dim2H + dimH + hTileIdx * tileH;
    uint32_t currentTileLength = currentTileTokens * currentTileH;
    
    // Cast(gradX0Local, gradX0Local, RoundMode::CAST_RINT, currentTileLength);
    // PipeBarrier<PIPE_V>();
    // Cast(gradX1Local, gradX1Local, RoundMode::CAST_RINT, currentTileLength);
    // PipeBarrier<PIPE_V>();
    
    DataCopyParams outCopyParams;
    outCopyParams.blockCount = currentTileTokens;
    outCopyParams.blockLen = currentTileH * sizeof(T);
    outCopyParams.srcStride = 0;
    outCopyParams.dstStride = (dim2H - currentTileH) * sizeof(T);
    
    if constexpr (std::is_same_v<T, float>) {
        DataCopyPad(gradXGm[gmOffset0], gradX0Local, outCopyParams);
        DataCopyPad(gradXGm[gmOffset1], gradX1Local, outCopyParams);
    } else {
        LocalTensor<T> gradX0TLocal = gradX0Local.template ReinterpretCast<T>();
        Cast(gradX0TLocal, gradX0Local, RoundMode::CAST_RINT, currentTileLength);
        PipeBarrier<PIPE_V>();
        LocalTensor<T> gradX1TLocal = gradX1Local.template ReinterpretCast<T>();
        Cast(gradX1TLocal, gradX1Local, RoundMode::CAST_RINT, currentTileLength);
        PipeBarrier<PIPE_V>();

        // AscendC::DumpTensor(gradX0TLocal, 10, currentTileLength);
        // AscendC::DumpTensor(gradX1TLocal, 11, currentTileLength);

        gradX0Queue.EnQue<T>(gradX0TLocal);
        gradX1Queue.EnQue<T>(gradX1TLocal);
        gradX0TLocal = gradX0Queue.DeQue<T>();
        gradX1TLocal = gradX1Queue.DeQue<T>();

        DataCopyPad(gradXGm[gmOffset0], gradX0TLocal, outCopyParams);
        DataCopyPad(gradXGm[gmOffset1], gradX1TLocal, outCopyParams);
    }
    
    // AscendC::DumpTensor(gradXGm[gmOffset0], 12, currentTileLength * 2);
    gradX0Queue.FreeTensor(gradX0Local);
    gradX1Queue.FreeTensor(gradX1Local);
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::ProcessTile(LocalTensor<float>& weightLocal, uint32_t tokenIdx, uint32_t hTileIdx, uint32_t currentTileTokens, uint32_t currentTileH)
{
    uint32_t computeSize = currentTileTokens * currentTileH;
    uint32_t copySize = currentTileTokens * tileH;
    AscendC::printf("tokenIdx %d hTileIdx %d currentTileTokens %d currentTileH %d .\n",
    tokenIdx, hTileIdx, currentTileTokens, currentTileH);

    // 1.copy in grad_y, x
    CopyInGradY(tokenIdx, hTileIdx, computeSize);
    CopyInX(tokenIdx, hTileIdx, currentTileTokens, currentTileH);

    // 2.clamp x0 x1
    if (hasClampLimit) {
        ClampX(computeSize);
    }

    // 3.compute silugrad 
    ComputeSiLUGrad(computeSize);
    
    // 4.update grad_y with weight and compute grad_weight
    if (hasWeight) {
        CopyInYOrigin(tokenIdx, hTileIdx, computeSize);
        AccumulateGradWeight(currentTileTokens, currentTileH, hTileIdx);
        UpdateGradY(weightLocal, currentTileTokens, currentTileH);
    }

    // 5.compute grad_x
    ComputeGradX(computeSize);

    // 6.grad_x clamp mask
    if (hasClampLimit) {
        ApplyClampMask(computeSize);
    }

    // 7.copy out grad_x
    CopyOutGradX(tokenIdx, hTileIdx, currentTileTokens, currentTileH);
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::Process()
{
    if ASCEND_IS_AIC {
        return;
    }

    if (blockIdx >= usedCoreNum) {
        return;
    }

    if (blockIdx > 0) {
        return;
    }
    AscendC::printf("Enter swiglu_group_quant_grad kernel Process.\n");
    
    uint32_t tokenEnd = tokenStart + tokensPerCore;
    if (tokenEnd > truncValue) {
        tokenEnd = truncValue;
    }
    uint32_t tokenIdx = tokenStart;
    while (tokenIdx < tokenEnd) {
        uint32_t currentTileTokens = tileTokens;
        if (tokenIdx + tileTokens > tokenEnd) {
            currentTileTokens = tokenEnd - tokenIdx;
        }
        
        LocalTensor<float> weightLocal;
        if (hasWeight) {
            CopyInTopkWeight(tokenIdx, currentTileTokens);
            weightLocal = weightQueue.DeQue<float>();
        }

        for (uint32_t hTileIdx = 0; hTileIdx < numHTiles; hTileIdx++) {
            uint32_t currentTileH = tileH;
            if (hTileIdx == numHTiles - 1) {
                currentTileH = dimH - hTileIdx * tileH;
            }
            // ProcessTile(weightLocal, tokenIdx, hTileIdx, currentTileTokens, currentTileH);
        }
        
        if (hasWeight) {
            CopyOutGradWeight(tokenIdx, currentTileTokens);
            weightQueue.FreeTensor(weightLocal);
        }
        
        tokenIdx += currentTileTokens;
        break;
    }

    SyncAll();
    ZeroOutTrunc();
}

} // namespace SwigluGroupQuantGradOp

#endif // SWIGLU_GROUP_QUANT_GRAD_H