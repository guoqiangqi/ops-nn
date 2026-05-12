/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quantize.h
 * \brief Quantize算子Kernel类定义
 *
 * 算法流程:
 * 1. CopyIn: 从GM搬入数据到UB (x, scales, zeroPoints)
 * 2. Compute: 
 *    - 类型转换: fp16/bf16 -> fp32
 *    - 元素计算: y = round(x / scales + zeroPoints)
 *    - 类型转换: fp32 -> int8/uint8/int32
 *    - Clip裁剪: uint8模式clip到[0, 255], int8模式clip到[-128, 127]
 * 3. CopyOut: 从UB搬出结果到GM
 */

#ifndef __QUANTIZE_H__
#define __QUANTIZE_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "quantize_tiling_data.h"
#include "quantize_tiling_key.h"
#include <type_traits>

namespace NsQuantize {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T, typename OUT_T = int32_t>
class Quantize {
public:
    __aicore__ inline Quantize() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR scales, GM_ADDR zeroPoints,
                                GM_ADDR y, QuantizeTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t offset, int32_t currentTileDataNum);
    __aicore__ inline void CopyOut(int64_t offset, int32_t currentTileDataNum);
    __aicore__ inline void Compute(int32_t currentTileDataNum);

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueScales;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueZP;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    TBuf<QuePosition::VECCALC> calcBuf1;
    TBuf<QuePosition::VECCALC> calcBuf2;

    GlobalTensor<T> xGm;
    GlobalTensor<float> scalesGm;
    GlobalTensor<float> zeroPointsGm;
    GlobalTensor<OUT_T> yGm;

    QuantizeTilingData* tiling;
    int32_t tileDataNum;
    bool hasZeroPoints;
    bool isPerTensor;
    int32_t minClipVal;
    int32_t maxClipVal;
    int32_t axis;
    int64_t channelSize;
    int64_t channelStride;
    int64_t innerSize;
};


template <typename T, typename OUT_T>
__aicore__ inline void Quantize<T, OUT_T>::Init(GM_ADDR x, GM_ADDR scales,
                                         GM_ADDR zeroPoints, GM_ADDR y,
                                         QuantizeTilingData* tilingData)
{
    tiling = (QuantizeTilingData*)tilingData;
    tileDataNum = tiling->tileDataNum;
    hasZeroPoints = tiling->hasZeroPoints;
    isPerTensor = tiling->isPerTensor;
    minClipVal = tiling->minIntValue;
    maxClipVal = tiling->maxIntValue;
    axis = tiling->axis;
    channelSize = tiling->channelSize;
    channelStride = tiling->channelStride;
    innerSize = tiling->innerSize;

    xGm.SetGlobalBuffer((__gm__ T*)x, tiling->totalLength);
    if (isPerTensor) {
        scalesGm.SetGlobalBuffer((__gm__ float*)scales, 1);
    } else {
        scalesGm.SetGlobalBuffer((__gm__ float*)scales, channelSize);
    }
    if (hasZeroPoints) {
        if (isPerTensor) {
            zeroPointsGm.SetGlobalBuffer((__gm__ float*)zeroPoints, 1);
        } else {
            zeroPointsGm.SetGlobalBuffer((__gm__ float*)zeroPoints, channelSize);
        }
    }
    yGm.SetGlobalBuffer((__gm__ OUT_T*)y, tiling->totalLength);

    pipe.InitBuffer(inQueueX, BUFFER_NUM, tileDataNum * sizeof(T));
    pipe.InitBuffer(inQueueScales, BUFFER_NUM, tileDataNum * sizeof(float));
    pipe.InitBuffer(inQueueZP, BUFFER_NUM, tileDataNum * sizeof(float));
    pipe.InitBuffer(calcBuf1, tileDataNum * sizeof(float));
    pipe.InitBuffer(calcBuf2, tileDataNum * sizeof(float));
    pipe.InitBuffer(outQueue, BUFFER_NUM, tileDataNum * sizeof(OUT_T));
}

template <typename T, typename OUT_T>
__aicore__ inline void Quantize<T, OUT_T>::CopyIn(int64_t offset, int32_t currentTileDataNum)
{
    LocalTensor<T> xUb = inQueueX.AllocTensor<T>();
    LocalTensor<float> scalesUb = inQueueScales.AllocTensor<float>();

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentTileDataNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(xUb, xGm[offset], copyParams, padParams);

    if (isPerTensor) {
        float scaleVal = scalesGm.GetValue(0);
        Duplicate(scalesUb, scaleVal, currentTileDataNum);
    } else {
        int64_t safeInnerSize = innerSize > 0 ? innerSize : 1;
        int64_t startChannel = offset / safeInnerSize;
        int64_t channelOffset = offset % safeInnerSize;
        
        if (channelOffset == 0 && currentTileDataNum <= safeInnerSize) {
            float scaleVal = scalesGm.GetValue(startChannel);
            Duplicate(scalesUb, scaleVal, currentTileDataNum);
        } else {
            int64_t endChannel = (offset + currentTileDataNum - 1) / safeInnerSize;
            int64_t channelCount = endChannel - startChannel + 1;
            
            if (channelCount <= 8) {
                int64_t ubOffset = 0;
                int64_t remaining = currentTileDataNum;
                
                for (int64_t c = 0; c < channelCount && remaining > 0; c++) {
                    int64_t firstChannelOffset = (c == 0) ? channelOffset : 0;
                    int64_t availableInChannel = safeInnerSize - firstChannelOffset;
                    int64_t fillLen = (remaining < availableInChannel) ? remaining : availableInChannel;
                    
                    float scaleVal = scalesGm.GetValue(startChannel + c);
                    Duplicate(scalesUb[ubOffset], scaleVal, fillLen);
                    
                    ubOffset += fillLen;
                    remaining -= fillLen;
                }
            } else {
                DataCopyExtParams scaleCopyParams{1, static_cast<uint32_t>(channelCount * sizeof(float)), 0, 0, 0};
                LocalTensor<float> scaleTmpUb = calcBuf1.Get<float>();
                DataCopyPad(scaleTmpUb, scalesGm[startChannel], scaleCopyParams, {false, 0, 0, 0});
                
                int64_t ubOffset = 0;
                int64_t remaining = currentTileDataNum;
                
                for (int64_t c = 0; c < channelCount && remaining > 0; c++) {
                    int64_t firstChannelOffset = (c == 0) ? channelOffset : 0;
                    int64_t availableInChannel = safeInnerSize - firstChannelOffset;
                    int64_t fillLen = (remaining < availableInChannel) ? remaining : availableInChannel;
                    
                    float scaleVal = scaleTmpUb.GetValue(c);
                    Duplicate(scalesUb[ubOffset], scaleVal, fillLen);
                    
                    ubOffset += fillLen;
                    remaining -= fillLen;
                }
            }
        }
    }

    inQueueX.EnQue(xUb);
    inQueueScales.EnQue(scalesUb);

    if (hasZeroPoints) {
        LocalTensor<float> zpUb = inQueueZP.AllocTensor<float>();
        if (isPerTensor) {
            float zpVal = zeroPointsGm.GetValue(0);
            Duplicate(zpUb, zpVal, currentTileDataNum);
        } else {
            int64_t safeInnerSize = innerSize > 0 ? innerSize : 1;
            int64_t startChannel = offset / safeInnerSize;
            int64_t channelOffset = offset % safeInnerSize;
            
            if (channelOffset == 0 && currentTileDataNum <= safeInnerSize) {
                float zpVal = zeroPointsGm.GetValue(startChannel);
                Duplicate(zpUb, zpVal, currentTileDataNum);
            } else {
                int64_t endChannel = (offset + currentTileDataNum - 1) / safeInnerSize;
                int64_t channelCount = endChannel - startChannel + 1;
                
                if (channelCount <= 8) {
                    int64_t ubOffset = 0;
                    int64_t remaining = currentTileDataNum;
                    
                    for (int64_t c = 0; c < channelCount && remaining > 0; c++) {
                        int64_t firstChannelOffset = (c == 0) ? channelOffset : 0;
                        int64_t availableInChannel = safeInnerSize - firstChannelOffset;
                        int64_t fillLen = (remaining < availableInChannel) ? remaining : availableInChannel;
                        
                        float zpVal = zeroPointsGm.GetValue(startChannel + c);
                        Duplicate(zpUb[ubOffset], zpVal, fillLen);
                        
                        ubOffset += fillLen;
                        remaining -= fillLen;
                    }
                } else {
                    DataCopyExtParams zpCopyParams{1, static_cast<uint32_t>(channelCount * sizeof(float)), 0, 0, 0};
                    LocalTensor<float> zpTmpUb = calcBuf2.Get<float>();
                    DataCopyPad(zpTmpUb, zeroPointsGm[startChannel], zpCopyParams, {false, 0, 0, 0});
                    
                    int64_t ubOffset = 0;
                    int64_t remaining = currentTileDataNum;
                    
                    for (int64_t c = 0; c < channelCount && remaining > 0; c++) {
                        int64_t firstChannelOffset = (c == 0) ? channelOffset : 0;
                        int64_t availableInChannel = safeInnerSize - firstChannelOffset;
                        int64_t fillLen = (remaining < availableInChannel) ? remaining : availableInChannel;
                        
                        float zpVal = zpTmpUb.GetValue(c);
                        Duplicate(zpUb[ubOffset], zpVal, fillLen);
                        
                        ubOffset += fillLen;
                        remaining -= fillLen;
                    }
                }
            }
        }
        inQueueZP.EnQue(zpUb);
    }
}

template <typename T, typename OUT_T>
__aicore__ inline void Quantize<T, OUT_T>::CopyOut(int64_t offset, int32_t currentTileDataNum)
{
    LocalTensor<OUT_T> resultUb = outQueue.DeQue<OUT_T>();

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentTileDataNum * sizeof(OUT_T)), 0, 0, 0};
    DataCopyPad(yGm[offset], resultUb, copyParams);

    outQueue.FreeTensor(resultUb);
}

template <typename T, typename OUT_T>
__aicore__ inline void Quantize<T, OUT_T>::Compute(int32_t currentTileDataNum)
{
    LocalTensor<T> xUb = inQueueX.DeQue<T>();
    LocalTensor<float> scalesUb = inQueueScales.DeQue<float>();
    LocalTensor<float> zpUb;
    if (hasZeroPoints) {
        zpUb = inQueueZP.DeQue<float>();
    }
    LocalTensor<float> calcUb = calcBuf1.Get<float>();
    LocalTensor<float> tmpUb = calcBuf2.Get<float>();
    LocalTensor<OUT_T> resultUb = outQueue.AllocTensor<OUT_T>();

    if constexpr (std::is_same_v<T, float>) {
        Adds(calcUb, xUb, 0.0f, currentTileDataNum);
    } else {
        Cast(calcUb, xUb, AscendC::RoundMode::CAST_NONE, currentTileDataNum);
    }

    PipeBarrier<PIPE_V>();

    Div(calcUb, calcUb, scalesUb, currentTileDataNum);

    if (hasZeroPoints) {
        PipeBarrier<PIPE_V>();
        Add(calcUb, calcUb, zpUb, currentTileDataNum);
    }

    PipeBarrier<PIPE_V>();

    if constexpr (std::is_same_v<OUT_T, int8_t>) {
        float clipMaxF = static_cast<float>(maxClipVal > 127 ? 127 : maxClipVal);
        float clipMinF = static_cast<float>(minClipVal < -128 ? -128 : minClipVal);
        Mins(calcUb, calcUb, clipMaxF, currentTileDataNum);
        PipeBarrier<PIPE_V>();
        Maxs(calcUb, calcUb, clipMinF, currentTileDataNum);
        PipeBarrier<PIPE_V>();
        LocalTensor<half> halfTmpUb = tmpUb.template ReinterpretCast<half>();
        Cast(halfTmpUb, calcUb, AscendC::RoundMode::CAST_ROUND, currentTileDataNum);
        PipeBarrier<PIPE_V>();
        Cast(resultUb, halfTmpUb, AscendC::RoundMode::CAST_ROUND, currentTileDataNum);
    } else if constexpr (std::is_same_v<OUT_T, uint8_t>) {
        float clipMaxF = static_cast<float>(maxClipVal > 255 ? 255 : maxClipVal);
        float clipMinF = static_cast<float>(minClipVal < 0 ? 0 : minClipVal);
        Mins(calcUb, calcUb, clipMaxF, currentTileDataNum);
        PipeBarrier<PIPE_V>();
        Maxs(calcUb, calcUb, clipMinF, currentTileDataNum);
        PipeBarrier<PIPE_V>();
        LocalTensor<half> halfTmpUb = tmpUb.template ReinterpretCast<half>();
        Cast(halfTmpUb, calcUb, AscendC::RoundMode::CAST_ROUND, currentTileDataNum);
        PipeBarrier<PIPE_V>();
        Cast(resultUb, halfTmpUb, AscendC::RoundMode::CAST_ROUND, currentTileDataNum);
    } else {
        float clipMaxF = static_cast<float>(maxClipVal);
        float clipMinF = static_cast<float>(minClipVal);
        Mins(calcUb, calcUb, clipMaxF, currentTileDataNum);
        PipeBarrier<PIPE_V>();
        Maxs(calcUb, calcUb, clipMinF, currentTileDataNum);
        PipeBarrier<PIPE_V>();
        Cast(resultUb, calcUb, AscendC::RoundMode::CAST_ROUND, currentTileDataNum);
    }

    PipeBarrier<PIPE_V>();

    inQueueX.FreeTensor(xUb);
    inQueueScales.FreeTensor(scalesUb);
    if (hasZeroPoints) {
        inQueueZP.FreeTensor(zpUb);
    }
    outQueue.EnQue(resultUb);
}

template <typename T, typename OUT_T>
__aicore__ inline void Quantize<T, OUT_T>::Process()
{
    if (tiling->totalLength == 0) {
        return;
    }

    int64_t coreId = GetBlockIdx();
    int64_t coreNum = tiling->coreNum;

    if (coreId >= coreNum) {
        return;
    }

    int64_t numEachCore = tiling->numEachCore;
    int64_t lastCoreNum = tiling->lastCoreNum;

    int64_t startOffset = coreId * numEachCore;
    int64_t totalDataForThisCore = numEachCore;
    if (coreId == coreNum - 1) {
        totalDataForThisCore += lastCoreNum;
    }

    if (totalDataForThisCore <= 0) {
        return;
    }

    int64_t loopCount = (totalDataForThisCore + tileDataNum - 1) / tileDataNum;
    int64_t offset = startOffset;
    int64_t remaining = totalDataForThisCore;

    for (int32_t i = 0; i < loopCount; i++) {
        int32_t currentTileDataNum = (remaining < tileDataNum) ? remaining : tileDataNum;
        CopyIn(offset, currentTileDataNum);
        Compute(currentTileDataNum);
        CopyOut(offset, currentTileDataNum);
        offset += currentTileDataNum;
        remaining -= currentTileDataNum;
    }
}

} // namespace NsQuantize

#endif // __QUANTIZE_H__