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
 * \file add_layer_norm_quant_split_d.h
 * \brief kernel for split d axis case
 */

#ifndef ADD_LAYER_NORM_QUANT_SPLIT_D_H_
#define ADD_LAYER_NORM_QUANT_SPLIT_D_H_

#include "kernel_operator.h"
#include "add_layer_norm_quant_helper.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM_SPLIT_D = 2;
constexpr int32_t BLOCK_SIZE_SPLIT_D = 32;
constexpr int32_t NUM_PER_BLK_FP32_SPLIT_D = 8;
constexpr int32_t NUM_PER_BLK_FP16_SPLIT_D = 16;
constexpr int32_t ELEM_PER_REP_FP32_SPLIT_D = 64;
constexpr float QUANT_MIN_SPLIT_D = -128.0f;
constexpr float QUANT_MAX_SPLIT_D = 127.0f;

#define IS_BIAS_ELEWISE_SPLIT_D ((TILING_KEY % 10) == 1)
#define IS_BIAS_BROADCAST_SPLIT_D ((TILING_KEY % 10) == 2)

template <typename T, typename S, int TILING_KEY>
class KernelAddLayerNormQuantSplitD {
public:
    __aicore__ inline KernelAddLayerNormQuantSplitD(TPipe* pipe)
    {
        Ppipe = pipe;
    }

    __aicore__ inline void Init(
        GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR beta, GM_ADDR bias, GM_ADDR scales1, GM_ADDR scales2,
        GM_ADDR zeroPoints1, GM_ADDR zeroPoints2, GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR layernormRes,
        GM_ADDR outScale1, GM_ADDR outScale2, GM_ADDR workspace, const AddLayerNormQuantTilingData* tiling)
    {
        blockIdx = GetBlockIdx();
        numCore = tiling->numCore;
        numLastDim = tiling->numLastDim;
        numFirstDim = tiling->numFirstDim;
        firstDimPerCore = tiling->firstDimPerCore;
        firstDimPerCoreTail = tiling->firstDimPerCoreTail;
        sliceSize = tiling->sliceSize;
        sliceNum = tiling->sliceNum;
        tailSliceSize = tiling->tailSliceSize;
        eps = tiling->eps;
        aveNum = tiling->aveFactor;
        gmOffset = tiling->gmOffset;
        scaleOffsetMode = tiling->scaleOffsetMode;
        isXOut = tiling->isXOut;

        scales1Exist = scaleOffsetMode >= 100;
        scales2Exist = scaleOffsetMode >= 200;
        isZeroPoint1Exist = scaleOffsetMode % 100 >= 10;
        isZeroPoint2Exist = scaleOffsetMode % 10 >= 1;

        biasExist = (bias != nullptr);

        if (layernormRes == nullptr) {
            layernormResExist = false;
        } else {
            layernormResExist = true;
            resGm.SetGlobalBuffer((__gm__ T*)layernormRes + blockIdx * gmOffset);
        }

        if (blockIdx < numCore - 1) {
            rowWork = firstDimPerCore;
        } else {
            rowWork = firstDimPerCoreTail;
        }

        sliceSizeAligned = ((sliceSize * sizeof(T) + BLOCK_SIZE_SPLIT_D - 1) / BLOCK_SIZE_SPLIT_D) * BLOCK_SIZE_SPLIT_D / sizeof(T);
        tailSliceSizeAligned = ((tailSliceSize * sizeof(T) + BLOCK_SIZE_SPLIT_D - 1) / BLOCK_SIZE_SPLIT_D) * BLOCK_SIZE_SPLIT_D / sizeof(T);

        x1Gm.SetGlobalBuffer((__gm__ T*)x1 + blockIdx * gmOffset);
        x2Gm.SetGlobalBuffer((__gm__ T*)x2 + blockIdx * gmOffset);
        gammaGm.SetGlobalBuffer((__gm__ T*)gamma);
        betaGm.SetGlobalBuffer((__gm__ T*)beta);
        if constexpr (IS_BIAS_ELEWISE_SPLIT_D) {
            biasGm.SetGlobalBuffer((__gm__ T*)bias + blockIdx * gmOffset);
        } else if constexpr (IS_BIAS_BROADCAST_SPLIT_D) {
            biasGm.SetGlobalBuffer((__gm__ T*)bias);
        }
        y1Gm.SetGlobalBuffer((__gm__ int8_t*)y1 + blockIdx * gmOffset);
        y2Gm.SetGlobalBuffer((__gm__ int8_t*)y2 + blockIdx * gmOffset);

        if (isXOut) {
            xOutGm.SetGlobalBuffer((__gm__ T*)x + blockIdx * gmOffset);
        }

        if (scales1Exist) {
            scales1Gm.SetGlobalBuffer((__gm__ S*)scales1);
        }
        if (scales2Exist) {
            scales2Gm.SetGlobalBuffer((__gm__ S*)scales2);
        }
        if (isZeroPoint1Exist) {
            zeroPoints1Gm.SetGlobalBuffer((__gm__ S*)zeroPoints1);
        }
        if (isZeroPoint2Exist) {
            zeroPoints2Gm.SetGlobalBuffer((__gm__ S*)zeroPoints2);
        }

        uint32_t maxSliceAligned = (sliceSizeAligned > tailSliceSizeAligned) ? sliceSizeAligned : tailSliceSizeAligned;
        uint32_t ubFactor = maxSliceAligned;

        Ppipe->InitBuffer(inQueX, BUFFER_NUM_SPLIT_D, 2 * ubFactor * sizeof(T));
        Ppipe->InitBuffer(inQueGammaBeta, BUFFER_NUM_SPLIT_D, 2 * ubFactor * sizeof(T));
        Ppipe->InitBuffer(outQueY, BUFFER_NUM_SPLIT_D, ubFactor * sizeof(int8_t));
        Ppipe->InitBuffer(outQueRes, BUFFER_NUM_SPLIT_D, ubFactor * sizeof(T));
        Ppipe->InitBuffer(xBufFp32, ubFactor * sizeof(float));
        Ppipe->InitBuffer(yBufFp32, ubFactor * sizeof(float));
        Ppipe->InitBuffer(zBufFp32, ubFactor * sizeof(float));
        Ppipe->InitBuffer(meanBuf, NUM_PER_BLK_FP32_SPLIT_D * sizeof(float));
        Ppipe->InitBuffer(varBuf, NUM_PER_BLK_FP32_SPLIT_D * sizeof(float));
        Ppipe->InitBuffer(reduceBuf, ELEM_PER_REP_FP32_SPLIT_D * sizeof(float));
        Ppipe->InitBuffer(scalesBuf, ubFactor * sizeof(float));
        if (isZeroPoint1Exist || isZeroPoint2Exist) {
            Ppipe->InitBuffer(offsetBuf, ubFactor * sizeof(float));
        }
#if __CCE_AICORE__ == 220
#else
        Ppipe->InitBuffer(tensorBuf, 32);
#endif
    }

    __aicore__ inline void Process()
    {
        for (uint32_t rowIdx = 0; rowIdx < rowWork; rowIdx++) {
            uint32_t rowOffset = rowIdx * numLastDim;
            float mean = ComputeMean(rowOffset);
            float variance = ComputeVariance(rowOffset, mean);
            float rstd = 1.0f / sqrt(variance + eps);

            for (uint32_t sliceIdx = 0; sliceIdx < sliceNum; sliceIdx++) {
                uint32_t curSliceSize = (sliceIdx == sliceNum - 1) ? tailSliceSize : sliceSize;
                uint32_t curSliceAligned = (sliceIdx == sliceNum - 1) ? tailSliceSizeAligned : sliceSizeAligned;
                uint32_t colOffset = rowOffset + sliceIdx * sliceSize;

                CopyInX1X2(colOffset, curSliceSize, curSliceAligned);
                CopyInGammaBeta(sliceIdx * sliceSize, curSliceSize, curSliceAligned);
                ComputeAddAndLayerNorm(colOffset, curSliceSize, curSliceAligned, mean, rstd);
                CopyOutLayernormRes(colOffset, curSliceSize, curSliceAligned);
                CopyInScales(sliceIdx * sliceSize, curSliceSize, curSliceAligned);
                ComputeQuant(curSliceSize, curSliceAligned);
                CopyOut(colOffset, curSliceSize);
            }
        }
    }

private:
    __aicore__ inline float ComputeMean(uint32_t rowOffset)
    {
        float sum = 0.0f;
        LocalTensor<float> reduceLocal = reduceBuf.Get<float>();

        for (uint32_t sliceIdx = 0; sliceIdx < sliceNum; sliceIdx++) {
            uint32_t curSliceSize = (sliceIdx == sliceNum - 1) ? tailSliceSize : sliceSize;
            uint32_t curSliceAligned = (sliceIdx == sliceNum - 1) ? tailSliceSizeAligned : sliceSizeAligned;
            uint32_t colOffset = rowOffset + sliceIdx * sliceSize;

            LocalTensor<T> x1x2Local = inQueX.AllocTensor<T>();

#if __CCE_AICORE__ == 220
            DataCopyPadExtParams<T> padParams;
            padParams.isPad = false;
            DataCopyExtParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = curSliceSize * sizeof(T);
            DataCopyPad(x1x2Local, x1Gm[colOffset], copyParams, padParams);
            DataCopyPad(x1x2Local[curSliceAligned], x2Gm[colOffset], copyParams, padParams);
#else
            LocalTensor<T> tensor_local = tensorBuf.Get<T>();
            DataCopyEx(x1x2Local, x1Gm[colOffset], tensor_local, curSliceSize);
            DataCopyEx(x1x2Local[curSliceAligned], x2Gm[colOffset], tensor_local, curSliceSize);
#endif
            inQueX.EnQue(x1x2Local);
            LocalTensor<T> x1x2Deq = inQueX.DeQue<T>();
            LocalTensor<float> xFp32 = xBufFp32.Get<float>();
            LocalTensor<float> yFp32 = yBufFp32.Get<float>();

            Cast(xFp32, x1x2Deq, RoundMode::CAST_NONE, curSliceSize);
            PipeBarrier<PIPE_V>();
            Cast(yFp32, x1x2Deq[curSliceAligned], RoundMode::CAST_NONE, curSliceSize);
            PipeBarrier<PIPE_V>();
            Add(xFp32, xFp32, yFp32, curSliceSize);
            PipeBarrier<PIPE_V>();

            if constexpr (IS_BIAS_ELEWISE_SPLIT_D) {
                LocalTensor<T> biasLocal = yFp32.ReinterpretCast<T>();
#if __CCE_AICORE__ == 220
                DataCopyPadExtParams<T> padParamsBias;
                padParamsBias.isPad = false;
                DataCopyExtParams copyParamsBias;
                copyParamsBias.blockCount = 1;
                copyParamsBias.blockLen = curSliceSize * sizeof(T);
                DataCopyPad(biasLocal, biasGm[colOffset], copyParamsBias, padParamsBias);
#else
                DataCopyEx(biasLocal, biasGm[colOffset], tensor_local, curSliceSize);
#endif
                PipeBarrier<PIPE_V>();
                LocalTensor<float> biasFp32 = zBufFp32.Get<float>();
                CastToFloat<T>(biasFp32, biasLocal, curSliceSize);
                PipeBarrier<PIPE_V>();
                Add(xFp32, xFp32, biasFp32, curSliceSize);
                PipeBarrier<PIPE_V>();
            }

            ReduceSum(reduceLocal, xFp32, yFp32, curSliceSize);
            PipeBarrier<PIPE_V>();
            event_t eventVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
            SetFlag<HardEvent::V_S>(eventVS);
            WaitFlag<HardEvent::V_S>(eventVS);
            sum += reduceLocal.GetValue(0);
            SetFlag<HardEvent::S_V>(eventVS);
            WaitFlag<HardEvent::S_V>(eventVS);

            inQueX.FreeTensor(x1x2Deq);
        }
        return sum * aveNum;
    }

    __aicore__ inline float ComputeVariance(uint32_t rowOffset, float mean)
    {
        float ssd = 0.0f;
        LocalTensor<float> reduceLocal = reduceBuf.Get<float>();
        LocalTensor<float> meanLocal = meanBuf.Get<float>();
        Duplicate(meanLocal, mean, NUM_PER_BLK_FP32_SPLIT_D);

        for (uint32_t sliceIdx = 0; sliceIdx < sliceNum; sliceIdx++) {
            uint32_t curSliceSize = (sliceIdx == sliceNum - 1) ? tailSliceSize : sliceSize;
            uint32_t curSliceAligned = (sliceIdx == sliceNum - 1) ? tailSliceSizeAligned : sliceSizeAligned;
            uint32_t colOffset = rowOffset + sliceIdx * sliceSize;

            LocalTensor<T> x1x2Local = inQueX.AllocTensor<T>();

#if __CCE_AICORE__ == 220
            DataCopyPadExtParams<T> padParams;
            padParams.isPad = false;
            DataCopyExtParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = curSliceSize * sizeof(T);
            DataCopyPad(x1x2Local, x1Gm[colOffset], copyParams, padParams);
            DataCopyPad(x1x2Local[curSliceAligned], x2Gm[colOffset], copyParams, padParams);
#else
            LocalTensor<T> tensor_local = tensorBuf.Get<T>();
            DataCopyEx(x1x2Local, x1Gm[colOffset], tensor_local, curSliceSize);
            DataCopyEx(x1x2Local[curSliceAligned], x2Gm[colOffset], tensor_local, curSliceSize);
#endif
            inQueX.EnQue(x1x2Local);
            LocalTensor<T> x1x2Deq = inQueX.DeQue<T>();
            LocalTensor<float> xFp32 = xBufFp32.Get<float>();
            LocalTensor<float> yFp32 = yBufFp32.Get<float>();
            LocalTensor<float> zFp32 = zBufFp32.Get<float>();

            Cast(xFp32, x1x2Deq, RoundMode::CAST_NONE, curSliceSize);
            PipeBarrier<PIPE_V>();
            Cast(yFp32, x1x2Deq[curSliceAligned], RoundMode::CAST_NONE, curSliceSize);
            PipeBarrier<PIPE_V>();
            Add(xFp32, xFp32, yFp32, curSliceSize);
            PipeBarrier<PIPE_V>();

            if constexpr (IS_BIAS_ELEWISE_SPLIT_D) {
                LocalTensor<T> biasLocal = yFp32.ReinterpretCast<T>();
#if __CCE_AICORE__ == 220
                DataCopyPadExtParams<T> padParamsBias;
                padParamsBias.isPad = false;
                DataCopyExtParams copyParamsBias;
                copyParamsBias.blockCount = 1;
                copyParamsBias.blockLen = curSliceSize * sizeof(T);
                DataCopyPad(biasLocal, biasGm[colOffset], copyParamsBias, padParamsBias);
#else
                DataCopyEx(biasLocal, biasGm[colOffset], tensor_local, curSliceSize);
#endif
                PipeBarrier<PIPE_V>();
                CastToFloat<T>(zFp32, biasLocal, curSliceSize);
                PipeBarrier<PIPE_V>();
                Add(xFp32, xFp32, zFp32, curSliceSize);
                PipeBarrier<PIPE_V>();
            }

            Sub(zFp32, xFp32, meanLocal, curSliceSize);
            PipeBarrier<PIPE_V>();
            Mul(yFp32, zFp32, zFp32, curSliceSize);
            PipeBarrier<PIPE_V>();

            ReduceSum(reduceLocal, yFp32, zFp32, curSliceSize);
            PipeBarrier<PIPE_V>();
            event_t eventVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
            SetFlag<HardEvent::V_S>(eventVS);
            WaitFlag<HardEvent::V_S>(eventVS);
            ssd += reduceLocal.GetValue(0);
            SetFlag<HardEvent::S_V>(eventVS);
            WaitFlag<HardEvent::S_V>(eventVS);

            inQueX.FreeTensor(x1x2Deq);
        }
        return ssd * aveNum;
    }

__aicore__ inline void CopyInX1X2(uint32_t colOffset, uint32_t size, uint32_t alignedSize)
    {
        LocalTensor<T> x1x2Local = inQueX.AllocTensor<T>();

#if __CCE_AICORE__ == 220
        DataCopyPadExtParams<T> padParams;
        padParams.isPad = false;
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = size * sizeof(T);
        DataCopyPad(x1x2Local, x1Gm[colOffset], copyParams, padParams);
        DataCopyPad(x1x2Local[alignedSize], x2Gm[colOffset], copyParams, padParams);
#else
        LocalTensor<T> tensor_local = tensorBuf.Get<T>();
        DataCopyEx(x1x2Local, x1Gm[colOffset], tensor_local, size);
        DataCopyEx(x1x2Local[alignedSize], x2Gm[colOffset], tensor_local, size);
#endif
        inQueX.EnQue(x1x2Local);
    }

    __aicore__ inline void CopyInGammaBeta(uint32_t sliceOffset, uint32_t size, uint32_t alignedSize)
    {
        LocalTensor<T> gammaBetaLocal = inQueGammaBeta.AllocTensor<T>();

#if __CCE_AICORE__ == 220
        DataCopyPadExtParams<T> padParams;
        padParams.isPad = false;
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = size * sizeof(T);
        DataCopyPad(gammaBetaLocal, gammaGm[sliceOffset], copyParams, padParams);
        DataCopyPad(gammaBetaLocal[alignedSize], betaGm[sliceOffset], copyParams, padParams);
#else
        LocalTensor<T> tensor_local = tensorBuf.Get<T>();
        DataCopyEx(gammaBetaLocal, gammaGm[sliceOffset], tensor_local, size);
        DataCopyEx(gammaBetaLocal[alignedSize], betaGm[sliceOffset], tensor_local, size);
#endif
        inQueGammaBeta.EnQue(gammaBetaLocal);
    }

    __aicore__ inline void ComputeAddAndLayerNorm(uint32_t colOffset, uint32_t size, uint32_t alignedSize, float mean, float rstd)
    {
        LocalTensor<T> x1x2Local = inQueX.DeQue<T>();
        LocalTensor<T> gammaBetaLocal = inQueGammaBeta.DeQue<T>();
        LocalTensor<float> xFp32 = xBufFp32.Get<float>();
        LocalTensor<float> yFp32 = yBufFp32.Get<float>();

        CastToFloat<T>(xFp32, x1x2Local, size);
        PipeBarrier<PIPE_V>();
        CastToFloat<T>(yFp32, x1x2Local[alignedSize], size);
        PipeBarrier<PIPE_V>();
        Add(xFp32, xFp32, yFp32, size);
        PipeBarrier<PIPE_V>();

        if constexpr (IS_BIAS_ELEWISE_SPLIT_D) {
            LocalTensor<T> biasLocal = yFp32.ReinterpretCast<T>();
#if __CCE_AICORE__ == 220
            DataCopyPadExtParams<T> padParamsBias;
            padParamsBias.isPad = false;
            DataCopyExtParams copyParamsBias;
            copyParamsBias.blockCount = 1;
            copyParamsBias.blockLen = size * sizeof(T);
            DataCopyPad(biasLocal, biasGm[colOffset], copyParamsBias, padParamsBias);
#else
            LocalTensor<T> tensor_local = tensorBuf.Get<T>();
            DataCopyEx(biasLocal, biasGm[colOffset], tensor_local, size);
#endif
            PipeBarrier<PIPE_V>();
            LocalTensor<float> biasFp32 = zBufFp32.Get<float>();
            CastToFloat<T>(biasFp32, biasLocal, size);
            PipeBarrier<PIPE_V>();
            Add(xFp32, xFp32, biasFp32, size);
            PipeBarrier<PIPE_V>();
        }

        if (isXOut) {
            LocalTensor<T> xOutLocal = outQueRes.AllocTensor<T>();
            if constexpr (is_same<T, float>::value) {
                Adds(xOutLocal, xFp32, 0.0f, size);
            } else {
                Cast(xOutLocal, xFp32, RoundMode::CAST_NONE, size);
            }
            PipeBarrier<PIPE_V>();
            outQueRes.EnQue(xOutLocal);
            LocalTensor<T> xOutDeq = outQueRes.DeQue<T>();
#if __CCE_AICORE__ == 220
            DataCopyExtParams copyParamsOut;
            copyParamsOut.blockCount = 1;
            copyParamsOut.blockLen = size * sizeof(T);
            DataCopyPad(xOutGm[colOffset], xOutDeq, copyParamsOut);
#else
            LocalTensor<T> tensor_local = tensorBuf.Get<T>();
            DataCopyEx(xOutGm[colOffset], xOutDeq, tensor_local, size);
#endif
            outQueRes.FreeTensor(xOutDeq);
        }

        LocalTensor<float> meanLocal = meanBuf.Get<float>();
        Duplicate(meanLocal, mean, NUM_PER_BLK_FP32_SPLIT_D);
        PipeBarrier<PIPE_V>();
        Sub(xFp32, xFp32, meanLocal, size);
        PipeBarrier<PIPE_V>();
        Muls(xFp32, xFp32, rstd, size);
        PipeBarrier<PIPE_V>();

        CastToFloat<T>(yFp32, gammaBetaLocal, size);
        PipeBarrier<PIPE_V>();
        Mul(xFp32, xFp32, yFp32, size);
        PipeBarrier<PIPE_V>();
        CastToFloat<T>(yFp32, gammaBetaLocal[alignedSize], size);
        PipeBarrier<PIPE_V>();
        Add(xFp32, xFp32, yFp32, size);
        PipeBarrier<PIPE_V>();

        inQueX.FreeTensor(x1x2Local);
        inQueGammaBeta.FreeTensor(gammaBetaLocal);
    }

    __aicore__ inline void CopyOutLayernormRes(uint32_t colOffset, uint32_t size, uint32_t alignedSize)
    {
        if (!layernormResExist) return;

        LocalTensor<float> xFp32 = xBufFp32.Get<float>();
        LocalTensor<T> resLocal = outQueRes.AllocTensor<T>();

        if constexpr (is_same<T, float>::value) {
            Adds(resLocal, xFp32, 0.0f, size);
        } else if constexpr (is_same<T, half>::value) {
            Cast(resLocal, xFp32, RoundMode::CAST_NONE, size);
        } else {
            Cast(resLocal, xFp32, RoundMode::CAST_RINT, size);
        }
        PipeBarrier<PIPE_V>();
        outQueRes.EnQue(resLocal);
        LocalTensor<T> resDeq = outQueRes.DeQue<T>();

#if __CCE_AICORE__ == 220
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = size * sizeof(T);
        DataCopyPad(resGm[colOffset], resDeq, copyParams);
#else
        LocalTensor<T> tensor_local = tensorBuf.Get<T>();
        DataCopyEx(resGm[colOffset], resDeq, tensor_local, size);
#endif
        outQueRes.FreeTensor(resDeq);
    }

    __aicore__ inline void CopyInScales(uint32_t sliceOffset, uint32_t size, uint32_t alignedSize)
    {
        if (!scales1Exist) return;

        LocalTensor<float> scalesLocal = scalesBuf.Get<float>();
        LocalTensor<S> scalesTmp = inQueX.AllocTensor<S>();

#if __CCE_AICORE__ == 220
        DataCopyPadExtParams<S> padParams;
        padParams.isPad = false;
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = size * sizeof(S);
        DataCopyPad(scalesTmp, scales1Gm[sliceOffset], copyParams, padParams);
#else
        LocalTensor<S> tensor_local = tensorBuf.Get<S>();
        DataCopyEx(scalesTmp, scales1Gm[sliceOffset], tensor_local, size);
#endif
        CastToFloat<S>(scalesLocal, scalesTmp, size);
        PipeBarrier<PIPE_V>();
        inQueX.FreeTensor(scalesTmp);

        if (isZeroPoint1Exist) {
            LocalTensor<float> offsetLocal = offsetBuf.Get<float>();
            LocalTensor<S> offsetTmp = inQueX.AllocTensor<S>();
#if __CCE_AICORE__ == 220
            DataCopyPad(offsetTmp, zeroPoints1Gm[sliceOffset], copyParams, padParams);
#else
            DataCopyEx(offsetTmp, zeroPoints1Gm[sliceOffset], tensor_local, size);
#endif
            CastToFloat<S>(offsetLocal, offsetTmp, size);
            PipeBarrier<PIPE_V>();
            inQueX.FreeTensor(offsetTmp);
        }
    }

    __aicore__ inline void ComputeQuant(uint32_t size, uint32_t alignedSize)
    {
        LocalTensor<float> xFp32 = xBufFp32.Get<float>();
        LocalTensor<float> yFp32 = yBufFp32.Get<float>();
        LocalTensor<float> scalesLocal = scalesBuf.Get<float>();
        LocalTensor<int8_t> yLocal = outQueY.AllocTensor<int8_t>();

        if (scales1Exist) {
            Mul(xFp32, xFp32, scalesLocal, size);
            PipeBarrier<PIPE_V>();
            if (isZeroPoint1Exist) {
                LocalTensor<float> offsetLocal = offsetBuf.Get<float>();
                Add(xFp32, xFp32, offsetLocal, size);
                PipeBarrier<PIPE_V>();
            }
        }

        Cast(xFp32.ReinterpretCast<int32_t>(), xFp32, RoundMode::CAST_RINT, size);
        PipeBarrier<PIPE_V>();
        SetDeqScale((half)1.0f);
        PipeBarrier<PIPE_V>();
        Cast(yFp32.ReinterpretCast<half>(), xFp32.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, size);
        PipeBarrier<PIPE_V>();
        Cast(yLocal, yFp32.ReinterpretCast<half>(), RoundMode::CAST_TRUNC, size);
        PipeBarrier<PIPE_V>();

        outQueY.EnQue(yLocal);
    }

    __aicore__ inline void CopyOut(uint32_t colOffset, uint32_t size)
    {
        LocalTensor<int8_t> yLocal = outQueY.DeQue<int8_t>();

#if __CCE_AICORE__ == 220
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = size;
        DataCopyPad(y1Gm[colOffset], yLocal, copyParams);
#else
        LocalTensor<int8_t> tensor_local = tensorBuf.Get<int8_t>();
        DataCopyEx(y1Gm[colOffset], yLocal, tensor_local, size);
#endif
        outQueY.FreeTensor(yLocal);
    }

private:
    TPipe* Ppipe = nullptr;
    TQue<QuePosition::VECIN, BUFFER_NUM_SPLIT_D> inQueX;
    TQue<QuePosition::VECIN, BUFFER_NUM_SPLIT_D> inQueGammaBeta;
    TQue<QuePosition::VECOUT, BUFFER_NUM_SPLIT_D> outQueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM_SPLIT_D> outQueRes;
    TBuf<TPosition::VECCALC> xBufFp32;
    TBuf<TPosition::VECCALC> yBufFp32;
    TBuf<TPosition::VECCALC> zBufFp32;
    TBuf<TPosition::VECCALC> meanBuf;
    TBuf<TPosition::VECCALC> varBuf;
    TBuf<TPosition::VECCALC> reduceBuf;
    TBuf<TPosition::VECCALC> scalesBuf;
    TBuf<TPosition::VECCALC> offsetBuf;
    TBuf<TPosition::VECCALC> tensorBuf;

    GlobalTensor<T> x1Gm, x2Gm, gammaGm, betaGm, biasGm, resGm, xOutGm;
    GlobalTensor<S> scales1Gm, scales2Gm, zeroPoints1Gm, zeroPoints2Gm;
    GlobalTensor<int8_t> y1Gm, y2Gm;

    uint32_t blockIdx;
    uint32_t numCore;
    uint32_t numLastDim;
    uint32_t numFirstDim;
    uint32_t firstDimPerCore;
    uint32_t firstDimPerCoreTail;
    uint32_t sliceSize;
    uint32_t sliceNum;
    uint32_t tailSliceSize;
    uint32_t sliceSizeAligned;
    uint32_t tailSliceSizeAligned;
    uint32_t rowWork;
    uint32_t gmOffset;
    uint32_t sliceIdx;
    float eps;
    float aveNum;
    uint32_t scaleOffsetMode;
    uint32_t isXOut;

    bool scales1Exist = false;
    bool scales2Exist = false;
    bool isZeroPoint1Exist = false;
    bool isZeroPoint2Exist = false;
    bool layernormResExist = false;
    bool biasExist = false;
};

#endif // ADD_LAYER_NORM_QUANT_SPLIT_D_H_
