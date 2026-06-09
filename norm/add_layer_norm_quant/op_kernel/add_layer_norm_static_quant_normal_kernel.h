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
 * \file add_layer_norm_static_quant_normal_kernel.h
 * \brief
 */

#ifndef ADD_LAYER_NORM_STATIC_QUANT_NORMAL_KERNEL_H_
#define ADD_LAYER_NORM_STATIC_QUANT_NORMAL_KERNEL_H_

#include "add_layer_norm_quant_base.h"

template <typename T, typename S, int TILING_KEY, int BUFFER_NUM = 1>
class KernelAddLayerNormStaticQuantNormal : public KernelAddLayerNormQuantBase<T, TILING_KEY, BUFFER_NUM> {
public:
    __aicore__ inline KernelAddLayerNormStaticQuantNormal(TPipe* pipe)
    {
        Ppipe = pipe;
    }

    template <typename TilingDataT>
    __aicore__ inline void Init(
        __gm__ uint8_t* x1, __gm__ uint8_t* x2, __gm__ uint8_t* gamma, __gm__ uint8_t* beta, __gm__ uint8_t* bias,
        __gm__ uint8_t* scales1, __gm__ uint8_t* scales2, __gm__ uint8_t* zeroPoints1, __gm__ uint8_t* zeroPoints2,
        __gm__ uint8_t* y1, __gm__ uint8_t* y2, __gm__ uint8_t* x, __gm__ uint8_t* layernormRes, __gm__ uint8_t* outScale1, __gm__ uint8_t* outScale2,
        __gm__ uint8_t* workspace, const TilingDataT* tiling)
    {
        this->InitBaseParams(tiling);
        this->InitInGlobalTensors(x1, x2, gamma, beta, bias);
        this->InitOutGlobalTensors(y1, y2, x);
        layernormResExist = (layernormRes != nullptr);
        if (layernormResExist) {
            resGm.SetGlobalBuffer((__gm__ T*)(layernormRes) + block_idx * this->gmOffset_);
        }

        this->scales1Exist = tiling->scaleOffsetMode >= 100;
        this->scales2Exist = tiling->scaleOffsetMode >= 200;
        this->isZeroPoint1Exist = tiling->scaleOffsetMode % 100 >= 10;
        this->isZeroPoint2Exist = tiling->scaleOffsetMode % 10 >= 1;

        scales1Gm.SetGlobalBuffer((__gm__ S*)scales1);
        scales2Gm.SetGlobalBuffer((__gm__ S*)scales2);
        zeroPoints1Gm.SetGlobalBuffer((__gm__ S*)zeroPoints1);
        zeroPoints2Gm.SetGlobalBuffer((__gm__ S*)zeroPoints2);

        /*
          UB = 3 * this->rowStep * alignedCol * sizeof(T)
              + 2 * this->rowStep * alignedCol * sizeof(float)
              + Count(gamma,beta,bias) * alignedCol * sizeof(T)
              + 512Bytes(256 + reduceOut)
        */
        Ppipe->InitBuffer(tensor_buf, 32);
        InitUBBuffers();
    }

    __aicore__ inline void InitUBBuffers()
    {
        int32_t alignedDim = layernormResExist ? this->numLastDimRoundUp32 : this->numLastDimAligned;
        Ppipe->InitBuffer(inRowsQue, BUFFER_NUM, ROUND_UP32(2 * this->rowStep * alignedDim * sizeof(T)));
        Ppipe->InitBuffer(outRowQue, BUFFER_NUM, ROUND_UP32(this->rowStep * alignedDim * sizeof(T)));
        Ppipe->InitBuffer(xBufFp32, ROUND_UP32(this->rowStep * alignedDim * sizeof(float)));
        Ppipe->InitBuffer(yBufFp32, ROUND_UP32(this->rowStep * alignedDim * sizeof(float)));
        Ppipe->InitBuffer(gammaBuf, ROUND_UP32(alignedDim * sizeof(T)));
        Ppipe->InitBuffer(betaBuf, ROUND_UP32(alignedDim * sizeof(T)));
        if constexpr (IS_BIAS_BROADCAST) {
            Ppipe->InitBuffer(biasBuf, ROUND_UP32(alignedDim * sizeof(T)));
        }
    }

    __aicore__ inline void ProcessOneBlock(uint64_t& gmOffset, uint64_t& gmOffsetScale, int32_t rowCount,
        int32_t elementCount, DataCopyPadParams& padParams, LocalTensor<T>& gammaLocal, LocalTensor<T>& betaLocal)
    {
        CopyInX1X2(gmOffset, rowCount, elementCount, padParams);
        AddX1X2Bias(elementCount, rowCount);
        CopyInScaleOffset(scales1Gm, zeroPoints1Gm, isZeroPoint1Exist);
        CopyOutAdditionalOutput(gmOffset, rowCount, elementCount);
        ComputeLayerNorm(gmOffset, rowCount, elementCount, gammaLocal, betaLocal);
        ComputeStaticQuant(rowCount, elementCount);
        CopyOut(gmOffset, gmOffsetScale, rowCount);
        gmOffset += static_cast<uint64_t>(rowCount) * this->numLastDim;
        gmOffsetScale += rowCount;
    }

    __aicore__ inline void Process()
    {
        int32_t rowMoveCnt = CEIL_DIV(this->rowWork, this->rowStep);
        CopyInGammaBeta();

        LocalTensor<T> betaLocal = betaBuf.template Get<T>();
        LocalTensor<T> gammaLocal = gammaBuf.template Get<T>();

        DataCopyPadParams padParams;
        if (this->lastDimPad) {
            padParams.isPad = true;
            padParams.paddingValue = 0;
            padParams.rightPadding = this->numLastDimAligned - this->numLastDim;
        }

        uint64_t gmOffset = 0;
        uint64_t gmOffsetScale = 0;
        int32_t alignedDim = layernormResExist ? this->numLastDimRoundUp32 : this->numLastDimAligned;

        for (int32_t rowIdx = 0; rowIdx < rowMoveCnt - 1; ++rowIdx) {
            ProcessOneBlock(gmOffset, gmOffsetScale, this->rowStep, alignedDim * this->rowStep, padParams, gammaLocal, betaLocal);
        }
        ProcessOneBlock(gmOffset, gmOffsetScale, this->rowTail_, alignedDim * this->rowTail_, padParams, gammaLocal, betaLocal);
    }

private:
    __aicore__ inline void DataCopyInPad(LocalTensor<T>& localTensor, GlobalTensor<T>& gmTensor, int32_t rowCount)
    {
        LocalTensor<T> tensor_local = tensor_buf.Get<T>();
#if __CCE_AICORE__ == 220
        uint32_t stride_ = (this->numLastDimRoundUp32 - this->numLastDimAligned) * sizeof(T) / 32;
        DataCopyExAlign(localTensor, gmTensor, tensor_local, this->numLastDim, stride_, rowCount);
#else
        for (auto i = 0; i < rowCount; i++) {
            DataCopyExV2(localTensor[i * this->numLastDimRoundUp32], gmTensor[i * this->numLastDim], tensor_local, this->numLastDim, 1);
        }
#endif
    }

    __aicore__ inline void CopyInX1X2(
        uint64_t gmOffset, int32_t rowCount, int32_t elementCount, DataCopyPadParams& padParams)
    {
        LocalTensor<T> x1x2LocalIn = inRowsQue.template AllocTensor<T>();

        if (layernormResExist) {
            DataCopyInPad(x1x2LocalIn[0], this->x1Gm[gmOffset], rowCount);
            DataCopyInPad(x1x2LocalIn[elementCount], this->x2Gm[gmOffset], rowCount);
            if constexpr (IS_BIAS_ELEWISE) {
                LocalTensor<T> biasLocal = yBufFp32.template Get<T>();
                if constexpr (is_same<float, T>::value) {
                    DataCopyInPad(biasLocal, this->biasGm[gmOffset], rowCount);
                } else {
                    DataCopyInPad(biasLocal[elementCount], this->biasGm[gmOffset], rowCount);
                }
            }
        } else {
            DataCopyEx(x1x2LocalIn[0], this->x1Gm[gmOffset], this->numLastDim, rowCount, padParams);
            DataCopyEx(x1x2LocalIn[elementCount], this->x2Gm[gmOffset], this->numLastDim, rowCount, padParams);
            if constexpr (IS_BIAS_ELEWISE) {
                LocalTensor<T> biasLocal = yBufFp32.template Get<T>();
                if constexpr (is_same<float, T>::value) {
                    DataCopyEx(biasLocal, this->biasGm[gmOffset], this->numLastDim, rowCount, padParams);
                } else {
                    DataCopyEx(biasLocal[elementCount], this->biasGm[gmOffset], this->numLastDim, rowCount, padParams);
                }
            }
        }
        inRowsQue.EnQue(x1x2LocalIn);
    }



    __aicore__ inline void AddBiasPerRow(int32_t rowCount, int32_t alignedStride, LocalTensor<float>& xLocalFp32, LocalTensor<float>& biasFp32)
    {
        for (int i = 0; i < rowCount; i++) {
            Add(xLocalFp32[i * alignedStride], biasFp32, xLocalFp32[i * alignedStride], this->numLastDim);
        }
    }

    __aicore__ inline void AddX1X2BiasFp32(int32_t elementCount, int32_t rowCount,
        LocalTensor<float> xLocalFp32, LocalTensor<T> x1Local, LocalTensor<T> x2Local)
    {
        auto alignedStride = layernormResExist ? this->numLastDimRoundUp32 : this->numLastDimAligned;
        Add(xLocalFp32, x1Local, x2Local, elementCount);
        PipeBarrier<PIPE_V>();
        if constexpr (IS_BIAS_BROADCAST) {
            auto biasLocal = biasBuf.template Get<T>();
            AddBiasPerRow(rowCount, alignedStride, xLocalFp32, biasLocal.template ReinterpretCast<float>());
        } else if constexpr (IS_BIAS_ELEWISE) {
            LocalTensor<float> yLocalFp32 = yBufFp32.Get<float>();
            Add(xLocalFp32, yLocalFp32, xLocalFp32, elementCount);
        }
    }

    __aicore__ inline void AddBiasBroadcastFp16(int32_t rowCount, int32_t alignedStride,
        LocalTensor<float>& xLocalFp32, LocalTensor<T>& x1x2Local)
    {
        auto biasLocal = biasBuf.template Get<T>();
        Cast(x1x2Local.template ReinterpretCast<float>(), biasLocal, RoundMode::CAST_NONE, this->numLastDim);
        PipeBarrier<PIPE_V>();
        AddBiasPerRow(rowCount, alignedStride, xLocalFp32, x1x2Local.template ReinterpretCast<float>());
    }

    __aicore__ inline void AddX1X2BiasFp16(int32_t elementCount, int32_t rowCount,
        LocalTensor<float> xLocalFp32, LocalTensor<float> yLocalFp32,
        LocalTensor<T> x1Local, LocalTensor<T> x2Local, LocalTensor<T> x1x2Local)
    {
        auto alignedStride = layernormResExist ? this->numLastDimRoundUp32 : this->numLastDimAligned;
        if constexpr (IS_BIAS_BROADCAST) {
            auto biasLocal = biasBuf.template Get<T>();
            Cast(xLocalFp32, x1Local, RoundMode::CAST_NONE, elementCount);
            Cast(yLocalFp32, x2Local, RoundMode::CAST_NONE, elementCount);
            PipeBarrier<PIPE_V>();
            Add(xLocalFp32, xLocalFp32, yLocalFp32, elementCount);
            Cast(x1x2Local.template ReinterpretCast<float>(), biasLocal, RoundMode::CAST_NONE, this->numLastDim);
            PipeBarrier<PIPE_V>();
            for (int i = 0; i < rowCount; i++) {
                Add(xLocalFp32[i * alignedStride], x1x2Local.template ReinterpretCast<float>(),
                    xLocalFp32[i * alignedStride], this->numLastDim);
            }
        } else if constexpr (IS_BIAS_ELEWISE) {
            auto biaslocal = yLocalFp32.ReinterpretCast<T>()[elementCount];
            Cast(xLocalFp32, x1Local, RoundMode::CAST_NONE, elementCount);
            PipeBarrier<PIPE_V>();
            Cast(yLocalFp32, biaslocal, RoundMode::CAST_NONE, elementCount);
            PipeBarrier<PIPE_V>();
            Add(xLocalFp32, xLocalFp32, yLocalFp32, elementCount);
            PipeBarrier<PIPE_V>();
            Cast(yLocalFp32, x2Local, RoundMode::CAST_NONE, elementCount);
            PipeBarrier<PIPE_V>();
            Add(xLocalFp32, xLocalFp32, yLocalFp32, elementCount);
        } else {
            Cast(xLocalFp32, x1Local, RoundMode::CAST_NONE, elementCount);
            PipeBarrier<PIPE_V>();
            Cast(yLocalFp32, x2Local, RoundMode::CAST_NONE, elementCount);
            PipeBarrier<PIPE_V>();
            Add(xLocalFp32, xLocalFp32, yLocalFp32, elementCount);
        }
    }

    __aicore__ inline void AddX1X2Bias(int32_t elementCount, int32_t rowCount)
    {
        LocalTensor<float> xLocalFp32 = xBufFp32.Get<float>();
        LocalTensor<float> yLocalFp32 = yBufFp32.Get<float>();
        LocalTensor<T> x1x2Local = inRowsQue.template DeQue<T>();
        auto x1Local = x1x2Local[0];
        auto x2Local = x1x2Local[elementCount];

        if constexpr (is_same<float, T>::value) {
            AddX1X2BiasFp32(elementCount, rowCount, xLocalFp32, x1Local, x2Local);
        } else {
            AddX1X2BiasFp16(elementCount, rowCount, xLocalFp32, yLocalFp32, x1Local, x2Local, x1x2Local);
        }
        PipeBarrier<PIPE_V>();
        inRowsQue.FreeTensor(x1x2Local);
    }

    __aicore__ inline void ConvertFp32ToOutputType(LocalTensor<T>& outLocal, LocalTensor<float>& xLocalFp32, int32_t elementCount)
    {
        if constexpr (is_same<T, float>::value) {
            Adds(outLocal, xLocalFp32, ZERO, elementCount);
        } else if constexpr (is_same<T, half>::value) {
            Cast(outLocal, xLocalFp32, RoundMode::CAST_NONE, elementCount);
        } else {
            Cast(outLocal, xLocalFp32, RoundMode::CAST_RINT, elementCount);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void DataCopyOut(GlobalTensor<T>& gmTensor, uint64_t gmOffset, LocalTensor<T>& localTensor, int32_t rowCount)
    {
        if (layernormResExist) {
            LocalTensor<T> tensor_local = tensor_buf.Get<T>();
#if __CCE_AICORE__ == 220
            uint32_t stride_ = (this->numLastDimRoundUp32 - this->numLastDimAligned) * sizeof(T) / 32;
            DataCopyExAlign(gmTensor[gmOffset], localTensor, tensor_local, this->numLastDim, stride_, rowCount);
#else
            for (auto i = 0; i < rowCount; i++) {
                DataCopyExV2(gmTensor[gmOffset + i * this->numLastDim], localTensor[i * this->numLastDimRoundUp32], tensor_local, this->numLastDim, 1);
            }
#endif
        } else {
            DataCopyEx(gmTensor[gmOffset], localTensor, this->numLastDim, rowCount);
        }
    }

    __aicore__ inline void CopyOutAdditionalOutput(uint64_t gmOffset, int32_t rowCount, int32_t elementCount)
    {
        if (!this->isXOut) return;

        LocalTensor<float> addBufLocal = xBufFp32.Get<float>();
        auto xLocal = outRowQue.template AllocTensor<T>();
        ConvertFp32ToOutputType(xLocal, addBufLocal, elementCount);
        outRowQue.template EnQue<T>(xLocal);

        auto x = outRowQue.template DeQue<T>();
        PipeBarrier<PIPE_V>();
        DataCopyOut(this->xGm, gmOffset, x, rowCount);
        outRowQue.FreeTensor(x);
    }

    __aicore__ inline void ComputeMeanAndSubtract(int32_t nums, LocalTensor<float>& xLocalFp32, LocalTensor<float>& yLocalFp32)
    {
        auto alignedStride = layernormResExist ? this->numLastDimRoundUp32 : this->numLastDimAligned;
        Muls(yLocalFp32, xLocalFp32, this->aveNum, xLocalFp32.GetSize() / sizeof(float));
        PipeBarrier<PIPE_V>();

        // reduce#1 for mean
        for (int32_t rid = 0; rid < nums; ++rid) {
            auto roundOffset = rid * alignedStride;
            auto aveLocalTemp = ReduceSumFP32(yLocalFp32[roundOffset], this->numLastDim); // aveLocalTemp <-- E(x)

            event_t eventSV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
            SetFlag<HardEvent::S_V>(eventSV);
            WaitFlag<HardEvent::S_V>(eventSV);
            Adds(xLocalFp32[roundOffset], xLocalFp32[roundOffset], aveLocalTemp * -1, this->numLastDim);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ComputeVarianceAndApplyGammaBeta(
        int32_t nums, int32_t elementCount, LocalTensor<float>& xLocalFp32, LocalTensor<float>& yLocalFp32,
        LocalTensor<T>& gammaLocal, LocalTensor<T>& betaLocal)
    {
        auto alignedStride = layernormResExist ? this->numLastDimRoundUp32 : this->numLastDimAligned;
        Mul(yLocalFp32, xLocalFp32, xLocalFp32, elementCount); // yLocalFp32 <-- (x - E(x))**2
        PipeBarrier<PIPE_V>();
        Muls(yLocalFp32, yLocalFp32, this->aveNum, elementCount); // yLocalFp32 <-- (x - E(x))**2 / N
        PipeBarrier<PIPE_V>();

        // reduce#2 for var
        for (int32_t rid = 0; rid < nums; ++rid) {
            auto roundOffset = rid * alignedStride;
            float varLocalTemp = ReduceSumFP32(yLocalFp32[roundOffset], this->numLastDim); // varLocalTemp <-- Var(x)
            float rstdLocalTemp = 1 / sqrt(varLocalTemp + this->eps);                      // rstdLocalTemp <-- rstd

            event_t eventSV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
            SetFlag<HardEvent::S_V>(eventSV);
            WaitFlag<HardEvent::S_V>(eventSV);
            Muls(xLocalFp32[roundOffset], xLocalFp32[roundOffset], rstdLocalTemp, this->numLastDim); // xLocalFp32 <-- (x - E(x)) * rstd
            PipeBarrier<PIPE_V>();
            ApplyGammaBetaPerRow(xLocalFp32[roundOffset], yLocalFp32, gammaLocal, betaLocal);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ApplyGammaBetaPerRow(
        LocalTensor<float>& xRowLocal, LocalTensor<float>& yLocalFp32,
        LocalTensor<T>& gammaLocal, LocalTensor<T>& betaLocal)
    {
        if constexpr (!is_same<T, float>::value) {
            Cast(yLocalFp32, gammaLocal, RoundMode::CAST_NONE, this->numLastDim);
            PipeBarrier<PIPE_V>();
            Mul(xRowLocal, yLocalFp32, xRowLocal, this->numLastDim);
            PipeBarrier<PIPE_V>();
            Cast(yLocalFp32, betaLocal, RoundMode::CAST_NONE, this->numLastDim);
            PipeBarrier<PIPE_V>();
            Add(xRowLocal, yLocalFp32, xRowLocal, this->numLastDim);
        } else {
            Mul(yLocalFp32, xRowLocal, gammaLocal, this->numLastDim);
            PipeBarrier<PIPE_V>();
            Add(xRowLocal, yLocalFp32, betaLocal, this->numLastDim);
        }
    }

    __aicore__ inline void ConvertLayernormOutputType(int32_t elementCount, LocalTensor<float>& xLocalFp32, LocalTensor<float>& yLocalFp32)
    {
        if constexpr (is_same<T, half>::value) {
            Cast(yLocalFp32.template ReinterpretCast<T>(), xLocalFp32, RoundMode::CAST_NONE, elementCount);
            PipeBarrier<PIPE_V>();
            Cast(xLocalFp32, yLocalFp32.template ReinterpretCast<T>(), RoundMode::CAST_NONE, elementCount);
            PipeBarrier<PIPE_V>();
        } else if constexpr (is_same<T, bfloat16_t>::value) {
            Cast(yLocalFp32.template ReinterpretCast<T>(), xLocalFp32, RoundMode::CAST_RINT, elementCount);
            PipeBarrier<PIPE_V>();
            Cast(xLocalFp32, yLocalFp32.template ReinterpretCast<T>(), RoundMode::CAST_NONE, elementCount);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void ComputeLayerNorm(
        int32_t gmOffset, int32_t nums, int32_t elementCount, LocalTensor<T>& gammaLocal, LocalTensor<T>& betaLocal)
    {
        LocalTensor<float> xLocalFp32 = xBufFp32.Get<float>();
        LocalTensor<float> yLocalFp32 = yBufFp32.Get<float>();

        ComputeMeanAndSubtract(nums, xLocalFp32, yLocalFp32);
        ComputeVarianceAndApplyGammaBeta(nums, elementCount, xLocalFp32, yLocalFp32, gammaLocal, betaLocal);

        if (!layernormResExist) {
            ConvertLayernormOutputType(elementCount, xLocalFp32, yLocalFp32);
        }
        CopyOutLayernormRes(gmOffset, nums, elementCount);
    }

    __aicore__ inline void CopyOutLayernormRes(int32_t gmOffset, int32_t nums, int32_t elementCount)
    {
        if (!layernormResExist) return;

        LocalTensor<float> xLocalFp32 = xBufFp32.Get<float>();
        LocalTensor<T> resLocal = outRowQue.template AllocTensor<T>();
        ConvertFp32ToOutputType(resLocal, xLocalFp32, elementCount);
        outRowQue.template EnQue<T>(resLocal);

        LocalTensor<T> resDeq = outRowQue.template DeQue<T>();
        DataCopyOut(this->resGm, gmOffset, resDeq, nums);
        outRowQue.FreeTensor(resDeq);
    }

    __aicore__ inline void ComputeStaticQuant(int32_t nums, int32_t elementCount)
    {
        if (!this->scales2Exist) {
            ComputeSoleStaticQuant(nums, elementCount);
        } else {
            ComputeDualStaticQuant(nums, elementCount);
        }
    }

    __aicore__ inline void ApplyScaleOffsetPerRow(int32_t nums, LocalTensor<float>& inputLocal, LocalTensor<float>& outputLocal,
        LocalTensor<float>& scalesFp32, bool hasOffset, LocalTensor<float>& tmpLocal, LocalTensor<S>& offsetsLocal, bool useCastToFloat, bool useMul)
    {
        auto alignedStride = layernormResExist ? this->numLastDimRoundUp32 : this->numLastDimAligned;
        for (int32_t rid = 0; rid < nums; ++rid) {
            if (useMul) {
                Mul(outputLocal[rid * alignedStride], inputLocal[rid * alignedStride], scalesFp32, this->numLastDim);
            } else {
                Div(outputLocal[rid * alignedStride], inputLocal[rid * alignedStride], scalesFp32, this->numLastDim);
            }
        }
        PipeBarrier<PIPE_V>();
        if (hasOffset) {
            if (useCastToFloat) {
                CastToFloat<S>(tmpLocal, offsetsLocal, this->numLastDim);
            } else {
                Cast(tmpLocal, offsetsLocal, RoundMode::CAST_NONE, this->numLastDim);
            }
            PipeBarrier<PIPE_V>();
            for (int32_t rid = 0; rid < nums; ++rid) {
                Add(outputLocal[rid * alignedStride], outputLocal[rid * alignedStride], tmpLocal, this->numLastDim);
            }
        }
    }

    __aicore__ inline void ComputeSoleStaticQuant(int32_t nums, int32_t elementCount)
    {
        LocalTensor<float> xLocalFp32 = xBufFp32.Get<float>(); // xLocalFp32 <-- y
        LocalTensor<float> yLocalFp32 = yBufFp32.Get<float>();
        auto alignedStride = layernormResExist ? this->numLastDimRoundUp32 : this->numLastDimAligned;

        LocalTensor<S> scalesOffsetLocal = inRowsQue.template DeQue<S>();
        LocalTensor<float> tmpLocal = scalesOffsetLocal.template ReinterpretCast<float>();
        auto scalesLocal = scalesOffsetLocal[0];
        auto offsetsLocal = scalesOffsetLocal[alignedStride];

        if (layernormResExist) {
            auto scalesFp32 = yLocalFp32[(nums - 1) * this->numLastDimRoundUp32];
            if constexpr (is_same<T, float>::value) {
                Adds(scalesFp32, scalesLocal, ZERO, this->numLastDim);
            } else {
                CastToFloat<T>(scalesFp32, scalesLocal, this->numLastDim);
            }
            PipeBarrier<PIPE_V>();
            ApplyScaleOffsetPerRow(nums, xLocalFp32, xLocalFp32, scalesFp32, isZeroPoint1Exist, tmpLocal, offsetsLocal, true, true);
        } else {
            auto scalesFp32 = yLocalFp32[(nums - 1) * this->numLastDimAligned];
            Cast(scalesFp32, scalesLocal, RoundMode::CAST_NONE, this->numLastDim);
            PipeBarrier<PIPE_V>();
            ApplyScaleOffsetPerRow(nums, xLocalFp32, xLocalFp32, scalesFp32, isZeroPoint1Exist, tmpLocal, offsetsLocal, false, false);
        }
        inRowsQue.FreeTensor(scalesOffsetLocal);
        PipeBarrier<PIPE_V>();

        LocalTensor<int8_t> yLocal = outRowQue.template AllocTensor<int8_t>();
        RoundFloat2Int8(yLocal, xLocalFp32, elementCount);
        PipeBarrier<PIPE_V>();
        outRowQue.EnQue(yLocal);
    }

    __aicore__ inline void ApplyScaleOffsetForQuant(
        int32_t nums, LocalTensor<float>& inputLocal, LocalTensor<float>& outputLocal,
        LocalTensor<S>& scalesOffsetLocal, bool hasOffset, bool useMul)
    {
        LocalTensor<float> tmpLocal = scalesOffsetLocal.template ReinterpretCast<float>();
        auto scalesLocal = scalesOffsetLocal[0];
        auto alignedStride = layernormResExist ? this->numLastDimRoundUp32 : this->numLastDimAligned;
        auto offsetsLocal = scalesOffsetLocal[alignedStride];

        if (layernormResExist) {
            auto scalesFp32 = outputLocal[(nums - 1) * this->numLastDimRoundUp32];
            CastToFloat<S>(scalesFp32, scalesLocal, this->numLastDim);
            PipeBarrier<PIPE_V>();
            ApplyScaleOffsetPerRow(nums, inputLocal, outputLocal, scalesFp32, hasOffset, tmpLocal, offsetsLocal, true, useMul);
        } else {
            auto scalesFp32 = outputLocal[(nums - 1) * this->numLastDimAligned];
            Cast(scalesFp32, scalesLocal, RoundMode::CAST_NONE, this->numLastDim);
            PipeBarrier<PIPE_V>();
            ApplyScaleOffsetPerRow(nums, inputLocal, outputLocal, scalesFp32, hasOffset, tmpLocal, offsetsLocal, false, useMul);
        }
    }

    __aicore__ inline void ComputeDualStaticQuant(int32_t nums, int32_t elementCount)
    {
        LocalTensor<float> xLocalFp32 = xBufFp32.Get<float>();
        LocalTensor<float> yLocalFp32 = yBufFp32.Get<float>();
        auto alignedStride = layernormResExist ? this->numLastDimRoundUp32 : this->numLastDimAligned;

        LocalTensor<S> scalesOffsetLocal = inRowsQue.template DeQue<S>();
        ApplyScaleOffsetForQuant(nums, xLocalFp32, yLocalFp32, scalesOffsetLocal, isZeroPoint1Exist, true);
        inRowsQue.FreeTensor(scalesOffsetLocal);
        PipeBarrier<PIPE_V>();

        CopyInScaleOffset(scales2Gm, zeroPoints2Gm, isZeroPoint2Exist);

        LocalTensor<int8_t> y12Local = outRowQue.template AllocTensor<int8_t>();
        auto y1Local = y12Local[0];
        auto y2Local = y12Local[nums * alignedStride];
        RoundFloat2Int8(y1Local, yLocalFp32, elementCount);
        PipeBarrier<PIPE_V>();

        // compute scales2
        scalesOffsetLocal = inRowsQue.template DeQue<S>();
        ApplyScaleOffsetForQuant(nums, xLocalFp32, xLocalFp32, scalesOffsetLocal, isZeroPoint2Exist, false);
        inRowsQue.FreeTensor(scalesOffsetLocal);
        PipeBarrier<PIPE_V>();

        RoundFloat2Int8(y2Local, xLocalFp32, elementCount);
        PipeBarrier<PIPE_V>();

        outRowQue.EnQue(y12Local);
    }

    __aicore__ inline void CopyOut(uint64_t gmOffset, uint64_t gmOffsetScale, int32_t rowCount)
    {
        LocalTensor<int8_t> outY12 = outRowQue.template DeQue<int8_t>();
        auto alignedStride = layernormResExist ? this->numLastDimRoundUp32 : this->numLastDimAligned;
        auto outY1 = outY12[0];
        auto outY2 = outY12[this->rowStep * alignedStride];

        if (layernormResExist) {
            LocalTensor<int8_t> tensor_local = tensor_buf.Get<int8_t>();
#if __CCE_AICORE__ == 220
            DataCopyExtParams dataCopyParams;
            dataCopyParams.blockCount = rowCount;
            dataCopyParams.blockLen = this->numLastDim * 1;
            dataCopyParams.srcStride = 0;
            dataCopyParams.dstStride = 0;
            DataCopyPad(this->y1Gm[gmOffset], outY1, dataCopyParams);
#else
            for(auto i = 0; i < rowCount; i++){
                DataCopyExV2(this->y1Gm[gmOffset + i * this->numLastDim], outY1[i * this->numLastDimRoundUp32], tensor_local, this->numLastDim, 1);
            }
#endif
            if (this->scales2Exist) {
                DataCopyExV2(this->y2Gm[gmOffset], outY2, tensor_local, this->numLastDim, rowCount);
            }
        } else {
            DataCopyEx(this->y1Gm[gmOffset], outY1, this->numLastDim, rowCount);
            if (this->scales2Exist) {
                DataCopyEx(this->y2Gm[gmOffset], outY2, this->numLastDim, rowCount);
            }
        }
        outRowQue.FreeTensor(outY12);
    }

    __aicore__ inline void CopyInGammaBeta()
    {
        LocalTensor<T> gammaLocal = gammaBuf.template Get<T>();
        LocalTensor<T> betaLocal = betaBuf.template Get<T>();
        if (layernormResExist) {
            LocalTensor<T> tensor_local = tensor_buf.Get<T>();
            DataCopyExV2(gammaLocal, this->gammaGm, tensor_local, this->numLastDim);
            PipeBarrier<PIPE_V>();
            DataCopyExV2(betaLocal, this->betaGm, tensor_local, this->numLastDim);
            PipeBarrier<PIPE_V>();
            if constexpr (IS_BIAS_BROADCAST) {
                LocalTensor<T> biasLocal = biasBuf.template Get<T>();
                DataCopyExV2(biasLocal, this->biasGm, tensor_local, this->numLastDim);
            }
        } else {
            DataCopyEx(gammaLocal, this->gammaGm, this->numLastDim);
            DataCopyEx(betaLocal, this->betaGm, this->numLastDim);
            if constexpr (IS_BIAS_BROADCAST) {
                LocalTensor<T> biasLocal = biasBuf.template Get<T>();
                DataCopyEx(biasLocal, this->biasGm, this->numLastDim);
            }
        }
    }

    __aicore__ inline void CopyInScaleOffset(GlobalTensor<S> scalesGM, GlobalTensor<S> offsetsGM, bool hasOffset)
    {
        LocalTensor<S> scalesOffsetCopyIn = inRowsQue.template AllocTensor<S>();
        LocalTensor<S> tensor_local = tensor_buf.Get<S>();
        auto alignedStride = layernormResExist ? this->numLastDimRoundUp32 : this->numLastDimAligned;
        if (layernormResExist) {
            DataCopyExV2(scalesOffsetCopyIn[0], scalesGM, tensor_local, this->numLastDim);
            if (hasOffset) {
                DataCopyExV2(scalesOffsetCopyIn[alignedStride], offsetsGM, tensor_local, this->numLastDim);
            }
        } else {
            DataCopyEx(scalesOffsetCopyIn[0], scalesGM, this->numLastDim);
            if (hasOffset) {
                DataCopyEx(scalesOffsetCopyIn[alignedStride], offsetsGM, this->numLastDim);
            }
        }
        inRowsQue.EnQue(scalesOffsetCopyIn);
    }

private:
    TPipe* Ppipe = nullptr;
    TQue<QuePosition::VECIN, BUFFER_NUM> inRowsQue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outRowQue;

    TBuf<TPosition::VECCALC> xBufFp32;
    TBuf<TPosition::VECCALC> yBufFp32;
    TBuf<TPosition::VECCALC> betaBuf;
    TBuf<TPosition::VECCALC> gammaBuf;
    TBuf<TPosition::VECCALC> biasBuf;
    TBuf<TPosition::VECCALC> tensor_buf;

    GlobalTensor<S> scales1Gm;
    GlobalTensor<S> scales2Gm;
    GlobalTensor<S> zeroPoints1Gm;
    GlobalTensor<S> zeroPoints2Gm;
    GlobalTensor<T> resGm;

    bool scales1Exist;
    bool scales2Exist;
    bool isZeroPoint1Exist;
    bool isZeroPoint2Exist;
    bool layernormResExist;
};

#endif // __ADD_LAYER_NORM_STATIC_QUANT_NORMAL_KERNEL_H_
