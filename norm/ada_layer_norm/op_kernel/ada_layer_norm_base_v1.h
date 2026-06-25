/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file ada_layer_norm_base_v1.h
 * \brief
 */
#include "ada_layer_norm_base.h"

using namespace AdaLayerNormNS;

template <typename X_DTYPE, typename WEIGHT_DTYPE, uint8_t OP_CODE>
__aicore__ inline void AdaLayerNormND<X_DTYPE, WEIGHT_DTYPE, OP_CODE>::ComputeMean(int64_t dataCount, float &meanValue)
{
    Muls(tmpFloat, xFloat, aveFactor, dataCount);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(eventIdVToMte2);
    WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2);
    ReduceSum(tmpFloat, tmpFloat, tmpFloat, dataCount);
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);
    meanValue += tmpFloat.GetValue(0);
}

template <typename X_DTYPE, typename WEIGHT_DTYPE, uint8_t OP_CODE>
__aicore__ inline void AdaLayerNormND<X_DTYPE, WEIGHT_DTYPE, OP_CODE>::ComputeVar(int64_t dataCount, float meanValue, float &varValue)
{
    Adds(tmpFloat, xFloat, -meanValue, dataCount);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(eventIdVToMte2);
    WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2);
    Mul(tmpFloat, tmpFloat, tmpFloat, dataCount);
    PipeBarrier<PIPE_V>();
    ReduceSum(tmpFloat, tmpFloat, tmpFloat, dataCount);
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);
    varValue += tmpFloat.GetValue(0);
}

template <typename X_DTYPE, typename WEIGHT_DTYPE, uint8_t OP_CODE>
__aicore__ inline void AdaLayerNormND<X_DTYPE, WEIGHT_DTYPE, OP_CODE>::BaseSliceCompute(int64_t rowIdx, int64_t batchIdx, float meanValue, float rstdValue)
{
    if constexpr (OP_CODE == BASE_V2_OP_CODE) {
        meanOutFloat.SetValue(batchIdx, meanValue);
        rstdOutFloat.SetValue(batchIdx, rstdValue);
    }
    int64_t offset = rowIdx * hiddenDim;
    int64_t scaleOffset = (rowIdx / seqLen) * hiddenDim;
    for (int64_t h = 0; h < hiddenDim; h += sliceSize) {
        int64_t dataCount = Min(sliceSize, hiddenDim - h);
        CopyInSlice(offset, scaleOffset + h, h, dataCount);
        ComputeSliceNorm(meanValue, rstdValue, dataCount);
        SetFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
        WaitFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
        Add(yFloat, meanFloat, shiftFloat, dataCount);
        SetFlag<HardEvent::V_MTE2>(eventIdVToMte2);
        WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2);
        BaseCopyOut(offset + h, 1, dataCount);
    }
}

template <typename X_DTYPE, typename WEIGHT_DTYPE, uint8_t OP_CODE>
__aicore__ inline void AdaLayerNormND<X_DTYPE, WEIGHT_DTYPE, OP_CODE>::QuantSliceCompute(
    int64_t rowIdx, int64_t batchIdx, float meanValue, float rstdValue)
{
    int64_t offset = rowIdx * hiddenDim;
    int64_t scaleOffset = (rowIdx / seqLen) * hiddenDim;
    // 计算量化系数
    float maxValue = 0.0f;
    for (int64_t h = 0; h < hiddenDim; h += sliceSize) {
        int64_t dataCount = Min(sliceSize, hiddenDim - h);
        CopyInSlice(offset, scaleOffset + h, h, dataCount);
        SetFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
        WaitFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
        ComputeSliceNorm(meanValue, rstdValue, dataCount);
        Add(xFloat, meanFloat, shiftFloat, dataCount);
        PipeBarrier<PIPE_V>();
        if (hasSmooth) {
            Mul(xFloat, xFloat, smoothFloat, dataCount);
            PipeBarrier<PIPE_V>();
        }
        Abs(yFloat, xFloat, dataCount);
        PipeBarrier<PIPE_V>();
        CopyOut(normGm[normOffset + h], xFloat, 1, dataCount);
        SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
        WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
        ReduceMaxCustom(reduceFloat, yFloat, dataCount);
        SetFlag<HardEvent::V_S>(eventIdVToS);
        WaitFlag<HardEvent::V_S>(eventIdVToS);
        maxValue = AscendC::Std::max(reduceFloat.GetValue(0), maxValue);
    }
    quantScaleFloat.SetValue(batchIdx, maxValue / MAX_INT8);
    // 计算量化输出
    for (int64_t h = 0; h < hiddenDim; h += sliceSize) {
        int64_t dataCount = Min(sliceSize, hiddenDim - h);
        CopyInAndCast(xFloat, normGm[normOffset + h], dataCount, DATA_COUNT);
        ComputeSliceQuant(maxValue, dataCount);
        CopyOut(quantOutGm[offset + h], yInt, 1, dataCount);
    }
}

template <typename X_DTYPE, typename WEIGHT_DTYPE, uint8_t OP_CODE>
__aicore__ inline void AdaLayerNormND<X_DTYPE, WEIGHT_DTYPE, OP_CODE>::ComputeSliceNorm(float meanValue, float rstdValue, int64_t dataCount)
{
    Adds(meanFloat, xFloat, -meanValue, dataCount);
    PipeBarrier<PIPE_V>();
    Muls(meanFloat, meanFloat, rstdValue, dataCount);
    PipeBarrier<PIPE_V>();
    if (hasWeight) {
        Mul(meanFloat, meanFloat, weightFloat, dataCount);
        PipeBarrier<PIPE_V>();
    }
    if (hasBias) {
        Add(meanFloat, meanFloat, biasFloat, dataCount);
        PipeBarrier<PIPE_V>();
    }
    Mul(meanFloat, meanFloat, scaleFloat, dataCount);
    PipeBarrier<PIPE_V>();
}

template <typename X_DTYPE, typename WEIGHT_DTYPE, uint8_t OP_CODE>
__aicore__ inline void AdaLayerNormND<X_DTYPE, WEIGHT_DTYPE, OP_CODE>::ComputeSliceQuant(float maxValue, int64_t dataCount)
{
    Muls(yFloat, xFloat, MAX_INT8 / maxValue, dataCount);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(eventIdVToMte2);
    WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2);
    Cast(yHalf, yFloat, RoundMode::CAST_RINT, dataCount);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
    WaitFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
    Cast(yInt, yHalf, RoundMode::CAST_ROUND, dataCount);
}

template <typename X_DTYPE, typename WEIGHT_DTYPE, uint8_t OP_CODE>
__aicore__ inline void AdaLayerNormND<X_DTYPE, WEIGHT_DTYPE, OP_CODE>::MultiCalMeanRstd(RowRange range, int64_t batchIdx)
{
    uint32_t srcShape[2] = {static_cast<uint32_t>(range.actualRowNum), 1};
    uint32_t dstShape[2] = {static_cast<uint32_t>(range.actualRowNum), static_cast<uint32_t>(hiddenDimCeil)};
    Muls(meanFloat, xFloat, aveFactor, range.dataCount);
    PipeBarrier<PIPE_V>();
    for (int64_t rowIdx = 0; rowIdx < range.actualRowNum; rowIdx++) {
        ReduceSum(reduceFloat[rowIdx], meanFloat[rowIdx * hiddenDimCeil], meanFloat[rowIdx * hiddenDimCeil], hiddenDim);
    }
    PipeBarrier<PIPE_V>();
    if constexpr (OP_CODE == BASE_V2_OP_CODE) {
        SetFlag<HardEvent::V_S>(eventIdVToS);
        WaitFlag<HardEvent::V_S>(eventIdVToS);
        for (int64_t rowIdx = 0; rowIdx < range.actualRowNum; rowIdx++) {
            meanOutFloat.SetValue(batchIdx + rowIdx, reduceFloat.GetValue(rowIdx));
        }
    }
    BroadCast<float, 2, 1>(meanFloat, reduceFloat, dstShape, srcShape);
    PipeBarrier<PIPE_V>();
    Sub(meanFloat, xFloat, meanFloat, range.dataCount);
    PipeBarrier<PIPE_V>();
    Mul(xFloat, meanFloat, meanFloat, range.dataCount);
    PipeBarrier<PIPE_V>();
    for (int64_t rowIdx = 0; rowIdx < range.actualRowNum; rowIdx++) {
        ReduceSum(reduceFloat[rowIdx], xFloat[rowIdx * hiddenDimCeil], xFloat[rowIdx * hiddenDimCeil], hiddenDim);
    }
    PipeBarrier<PIPE_V>();
    Muls(reduceFloat, reduceFloat, aveFactor, range.actualRowNum);
    PipeBarrier<PIPE_V>();
    Adds(reduceFloat, reduceFloat, epsilon, range.actualRowNum);
    PipeBarrier<PIPE_V>();
    Sqrt(reduceFloat, reduceFloat, range.actualRowNum);
    PipeBarrier<PIPE_V>();
    if constexpr (OP_CODE == BASE_V2_OP_CODE) {
        SetFlag<HardEvent::V_S>(eventIdVToS);
        WaitFlag<HardEvent::V_S>(eventIdVToS);
        for (int64_t rowIdx = 0; rowIdx < range.actualRowNum; rowIdx++) {
            rstdOutFloat.SetValue(batchIdx + rowIdx, ONE_FLOAT / reduceFloat.GetValue(rowIdx));
        }
    }
    BroadCast<float, 2, 1>(xFloat, reduceFloat, dstShape, srcShape);
    PipeBarrier<PIPE_V>();
}

template <typename X_DTYPE, typename WEIGHT_DTYPE, uint8_t OP_CODE>
__aicore__ inline void AdaLayerNormND<X_DTYPE, WEIGHT_DTYPE, OP_CODE>::MultiLayerNorm(RowRange range, int64_t batchIdx)
{
    SetFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
    WaitFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
    Div(yFloat, meanFloat, xFloat, range.dataCount);
    PipeBarrier<PIPE_V>();
    if constexpr (OP_CODE != QUANT_OP_CODE) {
        SetFlag<HardEvent::V_MTE2>(eventIdVToMte2);
        WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2);
    }
    if (hasWeight && !combineFused) {
        for (int64_t rowIdx = 0; rowIdx < range.actualRowNum; rowIdx++) {
            Mul(yFloat[rowIdx * hiddenDimCeil], yFloat[rowIdx * hiddenDimCeil], weightFloat, hiddenDim);
        }
        PipeBarrier<PIPE_V>();
    }
    if (hasBias && !combineFused) {
        for (int64_t rowIdx = 0; rowIdx < range.actualRowNum; rowIdx++) {
            Add(yFloat[rowIdx * hiddenDimCeil], yFloat[rowIdx * hiddenDimCeil], biasFloat, hiddenDim);
        }
        PipeBarrier<PIPE_V>();
    }
}

template <typename X_DTYPE, typename WEIGHT_DTYPE, uint8_t OP_CODE>
__aicore__ inline void AdaLayerNormND<X_DTYPE, WEIGHT_DTYPE, OP_CODE>::SingleLayerNorm(int64_t batchIdx)
{
    Muls(meanFloat, xFloat, aveFactor, hiddenDim);
    PipeBarrier<PIPE_V>();
    ReduceSum(reduceFloat, meanFloat, meanFloat, hiddenDim);
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);
    float meanValue = reduceFloat.GetValue(0);
    if constexpr (OP_CODE == BASE_V2_OP_CODE) {
        meanOutFloat.SetValue(batchIdx, meanValue);
    }

    Adds(meanFloat, xFloat, -meanValue, hiddenDim);
    PipeBarrier<PIPE_V>();
    Mul(xFloat, meanFloat, meanFloat, hiddenDim);
    PipeBarrier<PIPE_V>();
    ReduceSum(reduceFloat, xFloat, xFloat, hiddenDim);
    if constexpr (OP_CODE != QUANT_OP_CODE) {
        SetFlag<HardEvent::V_MTE2>(eventIdVToMte2);
        WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2);
    }
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);
    float rstdValue = ONE_FLOAT / sqrt(reduceFloat.GetValue(0) * aveFactor + epsilon);
    if constexpr (OP_CODE == BASE_V2_OP_CODE) {
        rstdOutFloat.SetValue(batchIdx, rstdValue);
    }

    SetFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
    WaitFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
    Muls(yFloat, meanFloat, rstdValue, hiddenDim);
    PipeBarrier<PIPE_V>();
    if (hasWeight && !combineFused) {
        Mul(yFloat, yFloat, weightFloat, hiddenDim);
        PipeBarrier<PIPE_V>();
    }
    if (hasBias && !combineFused) {
        Add(yFloat, yFloat, biasFloat, hiddenDim);
        PipeBarrier<PIPE_V>();
    }
}

template <typename X_DTYPE, typename WEIGHT_DTYPE, uint8_t OP_CODE>
__aicore__ inline void AdaLayerNormND<X_DTYPE, WEIGHT_DTYPE, OP_CODE>::Adaption(RowRange range)
{
    if (range.actualRowNum > 1) {
        int64_t yOffset = 0;
        for (int64_t rowIdx = range.rowStart; rowIdx < range.rowEnd; rowIdx++) {
            int64_t scaleOffset = (rowIdx / seqLen - range.batchStart) * hiddenDimCeil;
            Mul(yFloat[yOffset], yFloat[yOffset], scaleFloat[scaleOffset], hiddenDim);
            yOffset += hiddenDimCeil;
        }
        PipeBarrier<PIPE_V>();
        yOffset = 0;
        for (int64_t rowIdx = range.rowStart; rowIdx < range.rowEnd; rowIdx++) {
            int64_t shiftOffset = (rowIdx / seqLen - range.batchStart) * hiddenDimCeil;
            Add(yFloat[yOffset], yFloat[yOffset], shiftFloat[shiftOffset], hiddenDim);
            yOffset += hiddenDimCeil;
        }
    } else {
        Mul(yFloat, yFloat, scaleFloat, hiddenDim);
        PipeBarrier<PIPE_V>();
        Add(yFloat, yFloat, shiftFloat, hiddenDim);
    }
}

template <typename X_DTYPE, typename WEIGHT_DTYPE, uint8_t OP_CODE>
__aicore__ inline void AdaLayerNormND<X_DTYPE, WEIGHT_DTYPE, OP_CODE>::DynamicQuant(RowRange range, int64_t batchIdx)
{
    PipeBarrier<PIPE_V>();
    if (hasSmooth) {
        for (int64_t rowIdx = 0; rowIdx < range.actualRowNum; rowIdx++) {
            Mul(yFloat[rowIdx * hiddenDimCeil], yFloat[rowIdx * hiddenDimCeil], smoothFloat, hiddenDim);
        }
        PipeBarrier<PIPE_V>();
    }
    Abs(xFloat, yFloat, range.dataCount);
    PipeBarrier<PIPE_V>();
    if (range.actualRowNum > 1) {
        for (int64_t rowIdx = 0; rowIdx < range.actualRowNum; rowIdx++) {
            ReduceMaxCustom(reduceFloat[rowIdx], xFloat[rowIdx * hiddenDimCeil], hiddenDim);
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(eventIdVToS);
        WaitFlag<HardEvent::V_S>(eventIdVToS);
        for (int64_t rowIdx = 0; rowIdx < range.actualRowNum; rowIdx++) {
            quantScaleFloat.SetValue(batchIdx + rowIdx, reduceFloat.GetValue(rowIdx) / MAX_INT8);
        }
        Muls(reduceFloat, reduceFloat, FACTOR_INT8, range.actualRowNum);
        PipeBarrier<PIPE_V>();
        uint32_t srcShape[2] = {static_cast<uint32_t>(range.actualRowNum), 1};
        uint32_t dstShape[2] = {static_cast<uint32_t>(range.actualRowNum), static_cast<uint32_t>(hiddenDimCeil)};
        BroadCast<float, 2, 1>(xFloat, reduceFloat, dstShape, srcShape);
        PipeBarrier<PIPE_V>();
        Div(yFloat, yFloat, xFloat, range.dataCount);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(eventIdVToMte2);
        WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2);
    } else {
        ReduceMaxCustom(reduceFloat, xFloat, hiddenDim);
        SetFlag<HardEvent::V_MTE2>(eventIdVToMte2);
        WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2);
        SetFlag<HardEvent::V_S>(eventIdVToS);
        WaitFlag<HardEvent::V_S>(eventIdVToS);
        float maxValue = reduceFloat.GetValue(0);
        quantScaleFloat.SetValue(batchIdx, maxValue / MAX_INT8);
        Muls(yFloat, yFloat, MAX_INT8 / maxValue, range.dataCount);
        PipeBarrier<PIPE_V>();
    }
    Cast(yHalf, yFloat, RoundMode::CAST_RINT, range.dataCount);
    PipeBarrier<PIPE_V>();
    for (int64_t rowIdx = 0; rowIdx < range.actualRowNum; rowIdx++) {
        Cast(yInt[rowIdx * outIntCeil], yHalf[rowIdx * hiddenDimCeil], RoundMode::CAST_ROUND, hiddenDim);
    }
}

template <typename X_DTYPE, typename WEIGHT_DTYPE, uint8_t OP_CODE>
__aicore__ inline void AdaLayerNormND<X_DTYPE, WEIGHT_DTYPE, OP_CODE>::CopyInOtherData(int64_t offset, int64_t len)
{
    if (hasWeight) {
        CopyInAndCast(weightFloat, weightGm[offset], len, DATA_COUNT);
    }
    if (hasBias) {
        CopyInAndCast(biasFloat, biasGm[offset], len, DATA_COUNT);
    }
    if constexpr (OP_CODE == QUANT_OP_CODE) {
        if (hasSmooth) {
            CopyInAndCast(smoothFloat, smoothGm[offset], len, DATA_COUNT);
        }
    }
}

template <typename X_DTYPE, typename WEIGHT_DTYPE, uint8_t OP_CODE>
__aicore__ inline void AdaLayerNormND<X_DTYPE, WEIGHT_DTYPE, OP_CODE>::CopyInScaleShift(int64_t offset, uint16_t blockCount, int64_t len)
{
    DataCopyExtParams copyInParams{blockCount, static_cast<uint32_t>(len * sizeof(X_DTYPE)), 0, 0, 0};
    DataCopyPadExtParams<X_DTYPE> padParams{false, 0, 0, 0};
    if (blockCount > 1 && len < hiddenDimCeil) {
        padParams.isPad = true;
        padParams.paddingValue = 0;
        padParams.rightPadding = hiddenDimCeil - len;
    }
    if constexpr (std::is_same_v<X_DTYPE, float>) {
        DataCopyPad(scaleFloat, scaleGm[offset], copyInParams, padParams);
        DataCopyPad(shiftFloat, shiftGm[offset], copyInParams, padParams);
    } else {
        DataCopyPad(scaleFloat.ReinterpretCast<X_DTYPE>()[DATA_COUNT], scaleGm[offset], copyInParams, padParams);
        DataCopyPad(shiftFloat.ReinterpretCast<X_DTYPE>()[DATA_COUNT], shiftGm[offset], copyInParams, padParams);
    }
    PIPE_MTE2_V();
    int64_t scaleCount = blockCount > 1 ? blockCount * hiddenDimCeil : len;
    if constexpr (!std::is_same_v<X_DTYPE, float>) {
        Cast(scaleFloat, scaleFloat.ReinterpretCast<X_DTYPE>()[DATA_COUNT], RoundMode::CAST_NONE, scaleCount);
        Cast(shiftFloat, shiftFloat.ReinterpretCast<X_DTYPE>()[DATA_COUNT], RoundMode::CAST_NONE, scaleCount);
        PipeBarrier<PIPE_V>();
    }
    Adds(scaleFloat, scaleFloat, static_cast<float>(1), scaleCount);
    PipeBarrier<PIPE_V>();
}

template <typename X_DTYPE, typename WEIGHT_DTYPE, uint8_t OP_CODE>
__aicore__ inline void AdaLayerNormND<X_DTYPE, WEIGHT_DTYPE, OP_CODE>::CopyInSlice(
    int64_t offset, int64_t scaleOffset, int64_t h, int64_t len)
{
    CopyInAndCast(xFloat, xGm[offset + h], len, DATA_COUNT);
    CopyInScaleShift(scaleOffset, 1, len);
    CopyInOtherData(h, len);
}

template <typename X_DTYPE, typename WEIGHT_DTYPE, uint8_t OP_CODE>
__aicore__ inline void AdaLayerNormND<X_DTYPE, WEIGHT_DTYPE, OP_CODE>::CopyInX(int64_t offset, uint16_t blockCount, int64_t len)
{
    DataCopyExtParams copyInParams{blockCount, static_cast<uint32_t>(len * sizeof(X_DTYPE)), 0, 0, 0};
    DataCopyPadExtParams<X_DTYPE> padParams{false, 0, 0, 0};
    if (blockCount > 1 && len < hiddenDimCeil) {
        padParams.isPad = true;
        padParams.paddingValue = 0;
        padParams.rightPadding = hiddenDimCeil - len;
    }
    if constexpr (std::is_same_v<X_DTYPE, float>) {
        DataCopyPad(xFloat, xGm[offset], copyInParams, padParams);
    } else {
        DataCopyPad(xFloat.ReinterpretCast<X_DTYPE>()[DATA_COUNT], xGm[offset], copyInParams, padParams);
    }
    PIPE_MTE2_V();
    if constexpr (!std::is_same_v<X_DTYPE, float>) {
        Cast(xFloat, xFloat.ReinterpretCast<X_DTYPE>()[DATA_COUNT], RoundMode::CAST_NONE, blockCount * hiddenDimCeil);
        PipeBarrier<PIPE_V>();
    }
}

template <typename X_DTYPE, typename WEIGHT_DTYPE, uint8_t OP_CODE>
__aicore__ inline void AdaLayerNormND<X_DTYPE, WEIGHT_DTYPE, OP_CODE>::BaseCopyOut(int64_t offset, uint16_t blockCount, int64_t len)
{
    if constexpr (!std::is_same_v<X_DTYPE, float>) {
        PipeBarrier<PIPE_V>();
        int64_t dataCount = blockCount > 1 ? blockCount * hiddenDimCeil : len;
        Cast(yFloat.ReinterpretCast<X_DTYPE>(), yFloat, RoundMode::CAST_RINT, dataCount);
    }
    CopyOut(outGm[offset], yFloat.ReinterpretCast<X_DTYPE>(), blockCount, len);
}

template <typename X_DTYPE, typename WEIGHT_DTYPE, uint8_t OP_CODE>
__aicore__ inline void AdaLayerNormND<X_DTYPE, WEIGHT_DTYPE, OP_CODE>::CopyScaleOut(int64_t offset, int64_t len)
{
    DataCopyExtParams copyOutParams{1, static_cast<uint32_t>(len * sizeof(float)), 0, 0, 0};
    DataCopyPad(quantScaleGm[offset], quantScaleFloat, copyOutParams);
    SetFlag<HardEvent::MTE3_S>(eventIdMte3ToS);
    WaitFlag<HardEvent::MTE3_S>(eventIdMte3ToS);
}

template <typename X_DTYPE, typename WEIGHT_DTYPE, uint8_t OP_CODE>
__aicore__ inline void AdaLayerNormND<X_DTYPE, WEIGHT_DTYPE, OP_CODE>::CopyMeanRstdOut(int64_t offset, int64_t len)
{
    if constexpr (!std::is_same_v<X_DTYPE, float>) {
        Cast(meanOutFloat.ReinterpretCast<X_DTYPE>(), meanOutFloat, RoundMode::CAST_RINT, len);
        Cast(rstdOutFloat.ReinterpretCast<X_DTYPE>(), rstdOutFloat, RoundMode::CAST_RINT, len);
        event_t eventIdVToMte3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
    }
    DataCopyExtParams copyOutParams{1, static_cast<uint32_t>(len * sizeof(X_DTYPE)), 0, 0, 0};
    DataCopyPad(meanGm[offset], meanOutFloat.ReinterpretCast<X_DTYPE>(), copyOutParams);
    DataCopyPad(rstdGm[offset], rstdOutFloat.ReinterpretCast<X_DTYPE>(), copyOutParams);
    SetFlag<HardEvent::MTE3_S>(eventIdMte3ToS);
    WaitFlag<HardEvent::MTE3_S>(eventIdMte3ToS);
}

// 载入整行输入（必要时转 float）。bf16/fp16 经 stage 暂存后 Cast，fp32 直接搬入。
template <typename X_DTYPE, typename WEIGHT_DTYPE, uint8_t OP_CODE>
__aicore__ inline void AdaLayerNormND<X_DTYPE, WEIGHT_DTYPE, OP_CODE>::LoadFull(
    const LocalTensor<float>& dst, const GlobalTensor<X_DTYPE>& src, int64_t off, const LocalTensor<float>& stage)
{
    PIPE_V_MTE2();
    DataCopyExtParams copyInParams{1, static_cast<uint32_t>(hiddenDim * sizeof(X_DTYPE)), 0, 0, 0};
    DataCopyPadExtParams<X_DTYPE> padParams{false, 0, 0, 0};
    if constexpr (std::is_same_v<X_DTYPE, float>) {
        DataCopyPad(dst, src[off], copyInParams, padParams);
        PIPE_MTE2_V();
    } else {
        DataCopyPad(stage.ReinterpretCast<X_DTYPE>(), src[off], copyInParams, padParams);
        PIPE_MTE2_V();
        Cast(dst, stage.ReinterpretCast<X_DTYPE>(), RoundMode::CAST_NONE, hiddenDim);
        PipeBarrier<PIPE_V>();
    }
}

// 写出整行结果（必要时转回输入 dtype）。
template <typename X_DTYPE, typename WEIGHT_DTYPE, uint8_t OP_CODE>
__aicore__ inline void AdaLayerNormND<X_DTYPE, WEIGHT_DTYPE, OP_CODE>::StoreFull(
    int64_t off, const LocalTensor<float>& src, const LocalTensor<float>& stage)
{
    DataCopyExtParams copyOutParams{1, static_cast<uint32_t>(hiddenDim * sizeof(X_DTYPE)), 0, 0, 0};
    if constexpr (std::is_same_v<X_DTYPE, float>) {
        PIPE_V_MTE3();
        DataCopyPad(outGm[off], src, copyOutParams);
    } else {
        Cast(stage.ReinterpretCast<X_DTYPE>(), src, RoundMode::CAST_RINT, hiddenDim);
        PIPE_V_MTE3();
        DataCopyPad(outGm[off], stage.ReinterpretCast<X_DTYPE>(), copyOutParams);
    }
}

// 常驻融合切片路径：weight/bias/scale/shift 按 batch 融合为 combinedW/combinedB 并常驻复用，
// x 每行只读一次，显著降低切片场景的 MTE2 搬运量。
template <typename X_DTYPE, typename WEIGHT_DTYPE, uint8_t OP_CODE>
__aicore__ inline void AdaLayerNormND<X_DTYPE, WEIGHT_DTYPE, OP_CODE>::ResidentSliceProcess()
{
    LocalTensor<float> base = tmpBuf.Get<float>();
    LocalTensor<float> combinedW = base;
    LocalTensor<float> combinedB = base[hiddenDimCeil];
    LocalTensor<float> xRes = base[hiddenDimCeil * 2];
    LocalTensor<float> work = base[hiddenDimCeil * 3];
    LocalTensor<float> castStage = base[hiddenDimCeil * 4];
    LocalTensor<float> storeStage = base[hiddenDimCeil * 5];

    int64_t lastBatch = -1;
    // 与 StoreFull 中 MTE3->V 复用 storeStage/work 的栅栏配对，循环前预置一次。
    SetFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
    for (int64_t rowIdx = rowStart; rowIdx < rowEnd; rowIdx++) {
        // 等待上一行写出对 storeStage/work 的占用释放，再复用这些缓冲。
        WaitFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
        int64_t batch = rowIdx / seqLen;
        if (batch != lastBatch) {
            // combinedW = weight * (1 + scale)
            LoadFull(work, scaleGm, batch * hiddenDim, castStage);
            Adds(work, work, ONE_FLOAT, hiddenDim);
            PipeBarrier<PIPE_V>();
            if (hasWeight) {
                LoadFull(xRes, weightGm, 0, castStage);
                Mul(combinedW, xRes, work, hiddenDim);
            } else {
                Adds(combinedW, work, 0.0f, hiddenDim);
            }
            PipeBarrier<PIPE_V>();
            // combinedB = bias * (1 + scale) + shift
            if (hasBias) {
                LoadFull(xRes, biasGm, 0, castStage);
                Mul(xRes, xRes, work, hiddenDim);
                PipeBarrier<PIPE_V>();
                LoadFull(combinedB, shiftGm, batch * hiddenDim, castStage);
                Add(combinedB, combinedB, xRes, hiddenDim);
            } else {
                LoadFull(combinedB, shiftGm, batch * hiddenDim, castStage);
            }
            PipeBarrier<PIPE_V>();
            lastBatch = batch;
        }

        LoadFull(xRes, xGm, rowIdx * hiddenDim, castStage);
        // mean
        Muls(work, xRes, aveFactor, hiddenDim);
        PipeBarrier<PIPE_V>();
        ReduceSum(reduceFloat, work, work, hiddenDim);
        SetFlag<HardEvent::V_S>(eventIdVToS);
        WaitFlag<HardEvent::V_S>(eventIdVToS);
        float meanValue = reduceFloat.GetValue(0);
        // var
        Adds(work, xRes, -meanValue, hiddenDim);
        PipeBarrier<PIPE_V>();
        Mul(xRes, work, work, hiddenDim);
        PipeBarrier<PIPE_V>();
        ReduceSum(reduceFloat, xRes, xRes, hiddenDim);
        SetFlag<HardEvent::V_S>(eventIdVToS);
        WaitFlag<HardEvent::V_S>(eventIdVToS);
        float rstdValue = ONE_FLOAT / sqrt(reduceFloat.GetValue(0) * aveFactor + epsilon);
        // normalize + 融合调制
        Muls(work, work, rstdValue, hiddenDim);
        PipeBarrier<PIPE_V>();
        Mul(work, work, combinedW, hiddenDim);
        PipeBarrier<PIPE_V>();
        Add(work, work, combinedB, hiddenDim);
        PipeBarrier<PIPE_V>();
        StoreFull(rowIdx * hiddenDim, work, storeStage);
        SetFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
    }
    WaitFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
}
