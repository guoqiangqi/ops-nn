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
constexpr uint32_t CLAMP_BUFFER_INDEX = 2;
constexpr uint32_t SILU_GRAD_BUFFER_INDEX = 4;
constexpr uint32_t TMP_BUFFER_INDEX = 7;
constexpr uint32_t GRAD_WEIGHT_ACCUM_BUFFER_INDEX = 1;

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
    __aicore__ inline void UpdateGradY(uint32_t currentTileTokens, uint32_t currentTileH);
    __aicore__ inline void CopyOutGradWeight(uint32_t tokenIdx, uint32_t currentTileTokens);
    __aicore__ inline void CopyOutGradX(uint32_t tokenIdx, uint32_t hTileIdx, uint32_t currentTileTokens, uint32_t currentTileH);
    __aicore__ inline void ZeroOutTrunc();

    __aicore__ inline void ProcessTile(uint32_t tokenIdx, uint32_t hTileIdx, uint32_t currentTileTokens, uint32_t currentTileH);
    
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

    LocalTensor<T> gradYTLocalTensor;
    LocalTensor<T> xTLocalTensor;
    LocalTensor<float> gradYFloatLocalTensor;
    LocalTensor<float> xFloatLocalTensor;
    LocalTensor<float> x0FloatLocalTensor;
    LocalTensor<float> x1FloatLocalTensor;
    
    LocalTensor<float> x0TruncatedLocalTensor;
    LocalTensor<float> x1TruncatedLocalTensor;

    LocalTensor<float> sigmoidX0LocalTensor;
    LocalTensor<float> siluX0LocalTensor;
    LocalTensor<float> siluGradX0LocalTensor;
    LocalTensor<float> tmpLocalTensor;

    LocalTensor<float> weightLocalTensor;
    LocalTensor<T> yOriginTLocalTensor;
    LocalTensor<float> yOriginFloatLocalTensor;

    LocalTensor<float> gradWeightAccumLocalTensor;

    LocalTensor<float> gradX0FloatLocalTensor;
    LocalTensor<float> gradX1FloatLocalTensor;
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
    tileTokens = 3; // tilingData.tileTokens;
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
    // split x0 x1: +2 hasClampLimit: +2 silu/siluGrad: +3 tmp: +3(+1 hasClampLimit +2)
    pipe.InitBuffer(xQueue, BUFFER_NUM, tileTokens * tileH * 10 * sizeof(float));
    
    // pipe.InitBuffer(x0Buf, tileDataSize);
    // pipe.InitBuffer(x1Buf, tileDataSize);
    // pipe.InitBuffer(sigmoidX0Buf, tileDataSize);
    // pipe.InitBuffer(siluX0Buf, tileDataSize);
    // pipe.InitBuffer(siluGradX0Buf, tileDataSize);
    // pipe.InitBuffer(gradY0Buf, tileDataSize);
    // pipe.InitBuffer(tmpBuf, tileDataSize);
    
    if (hasWeight) {
        // gradWeightAccum: +1
        pipe.InitBuffer(weightQueue, BUFFER_NUM, AlignUp(tileTokens, uint32_t(8)) * sizeof(float) + tileDataSize);
        pipe.InitBuffer(yOriginQueue, BUFFER_NUM, tileDataSize);
        // pipe.InitBuffer(yOriginBuf, tileDataSize);
        // pipe.InitBuffer(gradWeightQueue, 1, tileTokens * sizeof(float));
        // pipe.InitBuffer(gradWeightAccumBuf, tileDataSize);
    }
    
    pipe.InitBuffer(gradX0Queue, 1, tileDataSize);
    pipe.InitBuffer(gradX1Queue, 1, tileDataSize);
    
    // uint32_t zeroOutBufSize = AlignUp(dim2H, ALIGN_NUM) * sizeof(T);
    // if (zeroOutBufSize < tileDataSize) {
    //     zeroOutBufSize = tileDataSize;
    // }
    // pipe.InitBuffer(zeroOutBuf, zeroOutBufSize);

    // if (truncValue < totalTokens) {
    //     uint32_t zeroOutBufSize = (AlignUp(dim2H, ALIGN_NUM) + ALIGN_NUM) * sizeof(float);
    //     pipe.InitBuffer(zeroQueue, BUFFER_NUM, zeroOutBufSize);
    // }
    
    // if (hasClampLimit) {
    //     pipe.InitBuffer(x0TruncatedBuf, tileDataSize);
    //     pipe.InitBuffer(x1TruncatedBuf, tileDataSize);
    //     pipe.InitBuffer(maskX0Buf, tileDataSize);
    //     pipe.InitBuffer(maskX1LeftBuf, tileDataSize);
    //     pipe.InitBuffer(maskX1RightBuf, tileDataSize);
    //     pipe.InitBuffer(maskX1Buf, tileDataSize);
    // }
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
    // AscendC::printf("Enter swiglu_group_quant_grad kernel Init.\n");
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
    uint32_t gmOffset = tokenIdx * dimH + hTileIdx * tileH;
    DataCopyParams gradYCopyParams;
    gradYCopyParams.blockCount = 1;
    gradYCopyParams.blockLen = computeSize * sizeof(T);
    gradYCopyParams.srcStride = 0;
    gradYCopyParams.dstStride = 0;
    DataCopyPadParams padParams{false, 0, 0, 0};
    if constexpr (std::is_same_v<T, float>) {
        gradYFloatLocalTensor = gradYTLocalTensor;
        DataCopyPad(gradYFloatLocalTensor, gradYGm[gmOffset], gradYCopyParams, padParams);
        gradYQueue.EnQue<float>(gradYFloatLocalTensor);
        gradYFloatLocalTensor = gradYQueue.DeQue<float>();
    } else {
        DataCopyPad(gradYTLocalTensor, gradYGm[gmOffset], gradYCopyParams, padParams);
        gradYQueue.EnQue<T>(gradYTLocalTensor);
        gradYTLocalTensor = gradYQueue.DeQue<T>();
        gradYFloatLocalTensor = gradYTLocalTensor.template ReinterpretCast<float>();
        Cast(gradYFloatLocalTensor, gradYTLocalTensor, RoundMode::CAST_NONE, computeSize);
        PipeBarrier<PIPE_V>();
    }
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::CopyInX(uint32_t tokenIdx, uint32_t hTileIdx, uint32_t currentTileTokens, uint32_t currentTileH)
{
    uint32_t copySize = currentTileTokens * currentTileH;
    DataCopyParams copyParams;
    copyParams.blockCount = currentTileTokens;
    copyParams.blockLen = currentTileH * sizeof(T);
    copyParams.srcStride = (dim2H - currentTileH) * sizeof(T);
    copyParams.dstStride = 0;
    DataCopyPadParams padParams{false, 0, 0, 0};
    LocalTensor<T> x0TLocalTensor;
    LocalTensor<T> x1TLocalTensor;
    if constexpr (std::is_same_v<T, float>) {
        xFloatLocalTensor = xTLocalTensor;
        x0FloatLocalTensor = xFloatLocalTensor;
        x1FloatLocalTensor = xFloatLocalTensor[copySize];
        uint32_t x0GmOffset = tokenIdx * dim2H + hTileIdx * tileH;
        DataCopyPad(x0FloatLocalTensor, xGm[x0GmOffset], copyParams, padParams); 
        uint32_t x1GmOffset = tokenIdx * dim2H + dimH + hTileIdx * tileH;
        DataCopyPad(x1FloatLocalTensor, xGm[x1GmOffset], copyParams, padParams);
        xQueue.EnQue<float>(xFloatLocalTensor);
        xFloatLocalTensor = xQueue.DeQue<float>();
    } else {
        x0TLocalTensor = xTLocalTensor;
        x1TLocalTensor = xTLocalTensor[copySize * sizeof(float) / sizeof(T)];
        uint32_t x0GmOffset = tokenIdx * dim2H + hTileIdx * tileH;
        DataCopyPad(x0TLocalTensor, xGm[x0GmOffset], copyParams, padParams); 
        uint32_t x1GmOffset = tokenIdx * dim2H + dimH + hTileIdx * tileH;
        DataCopyPad(x1TLocalTensor, xGm[x1GmOffset], copyParams, padParams);
        xQueue.EnQue<T>(xTLocalTensor);
        xTLocalTensor = xQueue.DeQue<T>();
        x0TLocalTensor = xTLocalTensor;
        x1TLocalTensor = xTLocalTensor[copySize * sizeof(float) / sizeof(T)];
        xFloatLocalTensor = xTLocalTensor.template ReinterpretCast<float>();
        x0FloatLocalTensor = x0TLocalTensor.template ReinterpretCast<float>();
        x1FloatLocalTensor = x1TLocalTensor.template ReinterpretCast<float>();
        Cast(x0FloatLocalTensor, x0TLocalTensor, RoundMode::CAST_NONE, copySize);
        Cast(x1FloatLocalTensor, x1TLocalTensor, RoundMode::CAST_NONE, copySize);
        PipeBarrier<PIPE_V>();
    }
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::ClampX(uint32_t computeSize)
{
    x0TruncatedLocalTensor = xFloatLocalTensor[tileLength * CLAMP_BUFFER_INDEX];
    x1TruncatedLocalTensor = xFloatLocalTensor[tileLength * CLAMP_BUFFER_INDEX + computeSize];
    Copy(x0TruncatedLocalTensor, x0FloatLocalTensor, computeSize);
    PipeBarrier<PIPE_V>();
    Copy(x1TruncatedLocalTensor, x1FloatLocalTensor, computeSize);
    PipeBarrier<PIPE_V>();

    Mins(x0FloatLocalTensor, x0FloatLocalTensor, clampLimit, computeSize);
    PipeBarrier<PIPE_V>();
    Maxs(x1FloatLocalTensor, x1FloatLocalTensor, -clampLimit, computeSize);
    PipeBarrier<PIPE_V>();
    Mins(x1FloatLocalTensor, x1FloatLocalTensor, clampLimit, computeSize);
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::CopyInTopkWeight(uint32_t tokenIdx, uint32_t currentTileTokens)
{
    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentTileTokens * sizeof(float);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPadParams padParams{false, 0, 0, 0};
    DataCopyPad(weightLocalTensor, weightGm[tokenIdx], copyParams, padParams);
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::CopyInYOrigin(uint32_t tokenIdx, uint32_t hTileIdx, uint32_t computeSize)
{
    uint32_t gmOffset = tokenIdx * dimH + hTileIdx * tileH;
    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = computeSize * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPadParams padParams{false, 0, 0, 0};

    if constexpr (std::is_same_v<T, float>) {
        yOriginFloatLocalTensor = yOriginTLocalTensor;
        DataCopyPad(yOriginFloatLocalTensor, yOriginGm[gmOffset], copyParams, padParams);
        yOriginQueue.EnQue<float>(yOriginFloatLocalTensor);
        yOriginFloatLocalTensor = yOriginQueue.DeQue<float>();
    } else {
        DataCopyPad(yOriginTLocalTensor, yOriginGm[gmOffset], copyParams, padParams);
        yOriginQueue.EnQue<T>(yOriginTLocalTensor);
        yOriginTLocalTensor = yOriginQueue.DeQue<T>();
        LocalTensor<float> yOriginFloatLocalTensor = yOriginTLocalTensor.template ReinterpretCast<float>();
        Cast(yOriginFloatLocalTensor, yOriginTLocalTensor, RoundMode::CAST_NONE, computeSize);
        PipeBarrier<PIPE_V>();
    }
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::ComputeSiLUGrad(uint32_t computeSize)
{
    sigmoidX0LocalTensor = xFloatLocalTensor[tileLength * SILU_GRAD_BUFFER_INDEX];
    siluX0LocalTensor = xFloatLocalTensor[tileLength * (SILU_GRAD_BUFFER_INDEX + 1)];
    siluGradX0LocalTensor = xFloatLocalTensor[tileLength * (SILU_GRAD_BUFFER_INDEX + 2)];
    tmpLocalTensor = xFloatLocalTensor[tileLength * TMP_BUFFER_INDEX];

    Exp(tmpLocalTensor, x0FloatLocalTensor, computeSize);
    PipeBarrier<PIPE_V>();
    Copy(sigmoidX0LocalTensor, tmpLocalTensor, computeSize);
    PipeBarrier<PIPE_V>();
    Adds(tmpLocalTensor, tmpLocalTensor, 1.0f, computeSize);
    PipeBarrier<PIPE_V>();
    Div(sigmoidX0LocalTensor, sigmoidX0LocalTensor, tmpLocalTensor, computeSize);
    PipeBarrier<PIPE_V>();
    
    Mul(siluX0LocalTensor, x0FloatLocalTensor, sigmoidX0LocalTensor, computeSize);
    PipeBarrier<PIPE_V>();
    
    Subs(tmpLocalTensor, (float)1.0, sigmoidX0LocalTensor, computeSize);
    PipeBarrier<PIPE_V>();
    Mul(tmpLocalTensor, tmpLocalTensor, x0FloatLocalTensor, computeSize);
    PipeBarrier<PIPE_V>();
    Adds(tmpLocalTensor, tmpLocalTensor, 1.0f, computeSize);
    PipeBarrier<PIPE_V>();
    Mul(siluGradX0LocalTensor, sigmoidX0LocalTensor, tmpLocalTensor, computeSize);
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::ComputeGradX(uint32_t computeSize)
{
    // update x0 to x0Grad
    Mul(x0FloatLocalTensor, gradYFloatLocalTensor, x1FloatLocalTensor, computeSize);
    PipeBarrier<PIPE_V>();
    Mul(x0FloatLocalTensor, x0FloatLocalTensor, siluGradX0LocalTensor, computeSize);
    PipeBarrier<PIPE_V>();
    // update x1 to x1Grad
    Mul(x1FloatLocalTensor, gradYFloatLocalTensor, siluX0LocalTensor, computeSize);
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::ApplyClampMask(uint32_t computeSize)
{
    LocalTensor<uint8_t> maskX0U8Local = tmpLocalTensor.template ReinterpretCast<uint8_t>();
    LocalTensor<uint8_t> maskX1LeftU8Local = tmpLocalTensor[tileLength].template ReinterpretCast<uint8_t>();
    LocalTensor<uint8_t> maskX1RightU8Local = tmpLocalTensor[tileLength * 2].template ReinterpretCast<uint8_t>();
    LocalTensor<uint8_t> maskX1U8Local = maskX1LeftU8Local;

    // reuse x0TruncatedLocalTensor/x1TruncatedLocalTensor
    LocalTensor<float> maskX0Local = x0TruncatedLocalTensor;
    LocalTensor<float> maskX1Local = x1TruncatedLocalTensor;
    
    CompareScalar(maskX0U8Local, x0TruncatedLocalTensor, clampLimit, CMPMODE::LT, computeSize);
    PipeBarrier<PIPE_V>();
    CompareScalar(maskX1LeftU8Local, x1TruncatedLocalTensor, -clampLimit, CMPMODE::GT, computeSize);
    PipeBarrier<PIPE_V>();
    CompareScalar(maskX1RightU8Local, x1TruncatedLocalTensor, clampLimit, CMPMODE::LT, computeSize);
    PipeBarrier<PIPE_V>();
    And(maskX1U8Local, maskX1LeftU8Local, maskX1RightU8Local, computeSize);
    PipeBarrier<PIPE_V>();

    LocalTensor<float> onesTensor = tmpLocalTensor[tileLength * 2];
    Duplicate(onesTensor, (float)1.0, computeSize);
    PipeBarrier<PIPE_V>();

    AscendC::DumpTensor(maskX0U8Local, 11, computeSize);
    AscendC::DumpTensor(maskX1U8Local, 12, computeSize);

    Select(maskX0Local, maskX0U8Local, onesTensor, static_cast<float>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, computeSize);
    PipeBarrier<PIPE_V>();
    Select(maskX1Local, maskX1U8Local, onesTensor, static_cast<float>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, computeSize);
    PipeBarrier<PIPE_V>();

    Mul(x0FloatLocalTensor, x0FloatLocalTensor, maskX0Local, computeSize);
    PipeBarrier<PIPE_V>();
    Mul(x1FloatLocalTensor, x1FloatLocalTensor, maskX1Local, computeSize);
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::AccumulateGradWeight(uint32_t currentTileTokens, uint32_t currentTileH, uint32_t hIdx)
{
    gradWeightAccumLocalTensor = weightLocalTensor[AlignUp(tileTokens, uint32_t(8))];
    uint32_t computeSize = currentTileTokens * currentTileH;
    AscendC::DumpTensor(gradYFloatLocalTensor, 8, currentTileTokens * currentTileH);
    Mul(yOriginFloatLocalTensor, yOriginFloatLocalTensor, gradYFloatLocalTensor, computeSize);
    PipeBarrier<PIPE_V>();
    
    if (hIdx == 0) {
        Copy(gradWeightAccumLocalTensor, yOriginFloatLocalTensor, computeSize);
        PipeBarrier<PIPE_V>();
    } else {
        Add(gradWeightAccumLocalTensor, gradWeightAccumLocalTensor, yOriginFloatLocalTensor, computeSize);
        PipeBarrier<PIPE_V>();
    }

    if (hIdx == numHTiles - 1) {
        for (uint32_t t = 0; t < currentTileTokens; t++) {
            // TODO reducesum 实际累加长度
            ReduceSum<float>(gradWeightAccumLocalTensor[t * currentTileH], gradWeightAccumLocalTensor[t * currentTileH], yOriginFloatLocalTensor, currentTileH);
            PipeBarrier<PIPE_V>();
        }
    }
    AscendC::DumpTensor(gradYFloatLocalTensor, 9, currentTileTokens * currentTileH);
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::UpdateGradY(uint32_t currentTileTokens, uint32_t currentTileH)
{
    // AscendC::DumpTensor(gradYFloatLocalTensor, 8, currentTileTokens * currentTileH);
    for (uint32_t t = 0; t < currentTileTokens; t++) {
        float weightVal = weightLocalTensor.GetValue(t);
        Muls(gradYFloatLocalTensor[t * currentTileH], gradYFloatLocalTensor[t * currentTileH], weightVal, currentTileH);
        PipeBarrier<PIPE_V>();
    }
    // AscendC::DumpTensor(gradYFloatLocalTensor, 9, currentTileTokens * currentTileH);
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::CopyOutGradWeight(uint32_t tokenIdx, uint32_t currentTileTokens)
{
    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = 1 * sizeof(float);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    for (uint32_t t = 0; t < currentTileTokens; t++) {
        DataCopyPad(gradWeightGm[tokenIdx + t], gradWeightAccumLocalTensor[t * tileH], copyParams);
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
    uint32_t gmOffset0 = tokenIdx * dim2H + hTileIdx * tileH;
    uint32_t gmOffset1 = tokenIdx * dim2H + dimH + hTileIdx * tileH;
    uint32_t currentTileLength = currentTileTokens * currentTileH;

    Copy(gradX0FloatLocalTensor, x0FloatLocalTensor, currentTileLength);
    PipeBarrier<PIPE_V>();
    Copy(gradX1FloatLocalTensor, x1FloatLocalTensor, currentTileLength);
    PipeBarrier<PIPE_V>();

    DataCopyParams outCopyParams;
    outCopyParams.blockCount = currentTileTokens;
    outCopyParams.blockLen = currentTileH * sizeof(T);
    outCopyParams.srcStride = 0;
    outCopyParams.dstStride = (dim2H - currentTileH) * sizeof(T);
    
    if constexpr (std::is_same_v<T, float>) {
        gradX0Queue.EnQue<float>(gradX0FloatLocalTensor);
        gradX0FloatLocalTensor = gradX0Queue.DeQue<float>();
        DataCopyPad(gradXGm[gmOffset0], gradX0FloatLocalTensor, outCopyParams);
        gradX1Queue.EnQue<float>(gradX1FloatLocalTensor);
        gradX1FloatLocalTensor = gradX1Queue.DeQue<float>();
        DataCopyPad(gradXGm[gmOffset1], gradX1FloatLocalTensor, outCopyParams);
    } else {
        LocalTensor<T> gradX0TLocalTensor = gradX0FloatLocalTensor.template ReinterpretCast<T>();
        Cast(gradX0TLocalTensor, gradX0FloatLocalTensor, RoundMode::CAST_RINT, currentTileLength);
        PipeBarrier<PIPE_V>();
        LocalTensor<T> gradX1TLocalTensor = gradX1FloatLocalTensor.template ReinterpretCast<T>();
        Cast(gradX1TLocalTensor, gradX1FloatLocalTensor, RoundMode::CAST_RINT, currentTileLength);
        PipeBarrier<PIPE_V>();
        gradX0Queue.EnQue<T>(gradX0TLocalTensor);
        gradX1Queue.EnQue<T>(gradX1TLocalTensor);
        gradX0TLocalTensor = gradX0Queue.DeQue<T>();
        gradX1TLocalTensor = gradX1Queue.DeQue<T>();
        DataCopyPad(gradXGm[gmOffset0], gradX0TLocalTensor, outCopyParams);
        DataCopyPad(gradXGm[gmOffset1], gradX1TLocalTensor, outCopyParams);
    }
}

template <typename T>
__aicore__ inline void SwigluGroupQuantGrad<T>::ProcessTile(uint32_t tokenIdx, uint32_t hTileIdx, uint32_t currentTileTokens, uint32_t currentTileH)
{
    uint32_t computeSize = currentTileTokens * currentTileH;
    uint32_t copySize = currentTileTokens * tileH;

    gradYTLocalTensor = gradYQueue.AllocTensor<T>();
    xTLocalTensor = xQueue.AllocTensor<T>();
    // AscendC::printf("tokenIdx %d hTileIdx %d currentTileTokens %d currentTileH %d .\n",
    // tokenIdx, hTileIdx, currentTileTokens, currentTileH);

    // 1.copy in grad_y, x
    CopyInGradY(tokenIdx, hTileIdx, computeSize);
    CopyInX(tokenIdx, hTileIdx, currentTileTokens, currentTileH);

    // AscendC::DumpTensor(gradYFloatLocalTensor, 1, computeSize);
    // AscendC::DumpTensor(x0FloatLocalTensor, 2, computeSize);
    // AscendC::DumpTensor(x1FloatLocalTensor, 3, computeSize);

    // 2.clamp x0 x1
    if (hasClampLimit) {
        ClampX(computeSize);
    }

    // AscendC::DumpTensor(x0FloatLocalTensor, 4, computeSize);
    // AscendC::DumpTensor(x1FloatLocalTensor, 5, computeSize);
    // AscendC::DumpTensor(x0TruncatedLocalTensor, 6, computeSize);
    // AscendC::DumpTensor(x1TruncatedLocalTensor, 7, computeSize);

    // 3.compute silugrad
    ComputeSiLUGrad(computeSize);
    // AscendC::DumpTensor(siluX0LocalTensor, 8, computeSize);
    // AscendC::DumpTensor(siluGradX0LocalTensor, 9, computeSize);
    // AscendC::DumpTensor(gradYFloatLocalTensor, 7, computeSize);
    // 4.update grad_y with weight and compute grad_weight
    if (hasWeight) {
        yOriginTLocalTensor = yOriginQueue.AllocTensor<T>();
        CopyInYOrigin(tokenIdx, hTileIdx, computeSize);
        // AccumulateGradWeight(currentTileTokens, currentTileH, hTileIdx);
        UpdateGradY(currentTileTokens, currentTileH);
    }

    // 5.compute grad_x
    ComputeGradX(computeSize);

    // AscendC::DumpTensor(gradYFloatLocalTensor, 10, computeSize);
    // AscendC::DumpTensor(x0FloatLocalTensor, 11, computeSize);
    // AscendC::DumpTensor(x1FloatLocalTensor, 12, computeSize);

    // 6.grad_x clamp mask
    if (hasClampLimit) {
        ApplyClampMask(computeSize);
    }

    AscendC::DumpTensor(x0FloatLocalTensor, 13, computeSize);
    AscendC::DumpTensor(x1FloatLocalTensor, 14, computeSize);

    // 7.copy out grad_x
    gradX0FloatLocalTensor = gradX0Queue.AllocTensor<float>();
    gradX1FloatLocalTensor = gradX1Queue.AllocTensor<float>();
    CopyOutGradX(tokenIdx, hTileIdx, currentTileTokens, currentTileH);

    if (hasWeight) {
        yOriginQueue.FreeTensor<float>(yOriginFloatLocalTensor);
    }
    gradYQueue.FreeTensor<float>(gradYFloatLocalTensor);
    xQueue.FreeTensor<float>(xFloatLocalTensor);
    gradX0Queue.FreeTensor<float>(gradX0FloatLocalTensor);
    gradX1Queue.FreeTensor<float>(gradX1FloatLocalTensor);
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
    // AscendC::printf("Enter swiglu_group_quant_grad kernel Process.\n");
    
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

        if (hasWeight) {
            weightLocalTensor = weightQueue.AllocTensor<float>();
            CopyInTopkWeight(tokenIdx, currentTileTokens);
            weightQueue.EnQue<float>(weightLocalTensor);
            weightLocalTensor = weightQueue.DeQue<float>();
        }

        for (uint32_t hTileIdx = 0; hTileIdx < numHTiles; hTileIdx++) {
            uint32_t currentTileH = tileH;
            if (hTileIdx == numHTiles - 1) {
                currentTileH = dimH - hTileIdx * tileH;
            }
            ProcessTile(tokenIdx, hTileIdx, currentTileTokens, currentTileH);
        }
        
        if (hasWeight) {
            CopyOutGradWeight(tokenIdx, currentTileTokens);
            weightQueue.FreeTensor(weightLocalTensor);
        }
        
        tokenIdx += currentTileTokens;
        break;
    }

    SyncAll();
    // ZeroOutTrunc();
}

} // namespace SwigluGroupQuantGradOp

#endif // SWIGLU_GROUP_QUANT_GRAD_H