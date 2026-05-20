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
 * \file add_layer_norm_static_quant_single_row_kernel.h
 * \brief
 */
#ifndef ADD_LAYER_NORM_STATIC_QUANT_SINGLE_ROW_KERNEL_H_
#define ADD_LAYER_NORM_STATIC_QUANT_SINGLE_ROW_KERNEL_H_

#include "add_layer_norm_quant_base.h"
#include "kernel_operator.h"

template <typename T, int TILING_KEY, int BUFFER_NUM = 1>
class KernelAddLayerNormDualStaticQuantSingleRow : public KernelAddLayerNormQuantBase<T, TILING_KEY, BUFFER_NUM> {
public:
    __aicore__ inline KernelAddLayerNormDualStaticQuantSingleRow(TPipe* pipe)
    {
        Ppipe = pipe;
    }

    __aicore__ inline void Init(
        __gm__ uint8_t* x1, __gm__ uint8_t* x2, __gm__ uint8_t* gamma, __gm__ uint8_t* beta, __gm__ uint8_t* bias,
        __gm__ uint8_t* scales1, __gm__ uint8_t* scales2, __gm__ uint8_t* zeroPoints1, __gm__ uint8_t* zeroPoints2,
        __gm__ uint8_t* y1, __gm__ uint8_t* y2, __gm__ uint8_t* x, __gm__ uint8_t* layernormRes, __gm__ uint8_t* fakeOut1, __gm__ uint8_t* fakeOut2,
        __gm__ uint8_t* workspace, const AddLayerNormQuantTilingData* tiling)
    {
        this->InitBaseParams(tiling);
        this->InitInGlobalTensors(x1, x2, gamma, beta, bias);
        this->InitOutGlobalTensors(y1, y2, x);
        if (layernormRes == nullptr) {
            // 不输出layernormRes，走v1
            layernormExist = false;
        }else {
            layernormExist = true;
            layernormGm.SetGlobalBuffer((__gm__ T*)(layernormRes) + block_idx * this->gmOffset_);
        }

        isZeroPoint1Exist = tiling->scaleOffsetMode % 100 >= 10;
        isZeroPoint2Exist = tiling->scaleOffsetMode % 10 >= 1;

        scales1Gm.SetGlobalBuffer((__gm__ T*)scales1);
        scales2Gm.SetGlobalBuffer((__gm__ T*)scales2);
        if (isZeroPoint1Exist) {
            zeroPoints1Gm.SetGlobalBuffer((__gm__ T*)zeroPoints1);
        }
        if (isZeroPoint2Exist) {
            zeroPoints2Gm.SetGlobalBuffer((__gm__ T*)zeroPoints2);
        }
#if __CCE_AICORE__ == 220
        Ppipe->InitBuffer(tensor_buf, 0);
#else
        Ppipe->InitBuffer(tensor_buf, 32);
#endif
        // single row
        Ppipe->InitBuffer(rowInQue, BUFFER_NUM, this->numLastDimAligned * sizeof(T));            // 2
        Ppipe->InitBuffer(rowOutQue, BUFFER_NUM, this->numLastDimAligned * sizeof(T));           // 2
        Ppipe->InitBuffer(quantizeOutQue, BUFFER_NUM, this->numLastDimAligned * sizeof(int8_t)); // 1
        Ppipe->InitBuffer(tmpBuf, 3 * this->numLastDimAligned * sizeof(float));                  // 12
    }

    __aicore__ inline void Process()
    {
        uint32_t gm_offset = 0;
        for (uint32_t row_idx = 0; row_idx < this->rowWork; ++row_idx) {
            CopyInAddSingleRow(gm_offset);
            precision_compute_single_row(gm_offset);
            gm_offset += this->numLastDim;
        }
    }

private:
    __aicore__ inline void CopyInAddSingleRow(uint32_t gm_offset)
    {
        LocalTensor<float> tmpTensors = tmpBuf.Get<float>();

        LocalTensor<T> x1x2Fp32 = tmpTensors.ReinterpretCast<T>()[0];
        LocalTensor<T> x1In = x1x2Fp32[0];
        LocalTensor<T> x2In = x1x2Fp32[this->numLastDimAligned];

        LocalTensor<T> biasIn = rowInQue.template AllocTensor<T>();
        LocalTensor<T> tensor_local = tensor_buf.Get<T>();

        DataCopyEx(x1In, this->x1Gm[gm_offset], tensor_local, this->numLastDim);
        PipeBarrier<PIPE_V>();
        DataCopyEx(x2In, this->x2Gm[gm_offset], tensor_local, this->numLastDim);
        PipeBarrier<PIPE_V>();
        DataCopyEx(biasIn, this->biasGm, tensor_local, this->numLastDim);

        rowInQue.EnQue(biasIn);
        auto biasTensor = rowInQue.template DeQue<T>();

        if constexpr (is_same<float, T>::value) {
            LocalTensor<float> x1Fp32 = tmpTensors[0];
            LocalTensor<float> x2Fp32 = tmpTensors[this->numLastDimAligned];
            Add(x1Fp32, x1Fp32, x2Fp32, this->numLastDim);
            PipeBarrier<PIPE_V>();
            if constexpr (IS_BIAS_ELEWISE || IS_BIAS_BROADCAST) {
                rowInQue.EnQue(biasIn);
                auto biasTensor = rowInQue.template DeQue<T>();
                Add(x1Fp32, x1Fp32, biasTensor, this->numLastDim);
                PipeBarrier<PIPE_V>();
                rowInQue.FreeTensor(biasTensor);
            }
            if (this->isXOut) {
                auto xOutTensor = rowOutQue.template AllocTensor<T>();
                Adds(xOutTensor, x1Fp32, ZERO, this->numLastDim);
                rowOutQue.template EnQue<T>(xOutTensor);
                auto xOut = rowOutQue.template DeQue<T>();
                DataCopyEx(this->xGm[gm_offset], xOut, tensor_local, this->numLastDim);
                rowOutQue.FreeTensor(xOut);
            }
        } else {
            LocalTensor<float> xTensor = tmpTensors[0];
            LocalTensor<float> yTensor = tmpTensors[this->numLastDimAligned];
            LocalTensor<float> zTensor = tmpTensors[this->numLastDimAligned * 2];

            Cast(yTensor, x1In, RoundMode::CAST_NONE, this->numLastDimAligned);
            Cast(zTensor, x2In, RoundMode::CAST_NONE, this->numLastDimAligned);
            PipeBarrier<PIPE_V>();
            Add(yTensor, yTensor, zTensor, this->numLastDim);
            PipeBarrier<PIPE_V>();
            if constexpr (IS_BIAS_ELEWISE || IS_BIAS_BROADCAST) {
                rowInQue.EnQue(biasIn);
                auto biasTensor = rowInQue.template DeQue<T>();
                Cast(xTensor, biasTensor, RoundMode::CAST_NONE, this->numLastDimAligned);
                PipeBarrier<PIPE_V>();
                Add(xTensor, xTensor, yTensor, this->numLastDim);
                rowInQue.FreeTensor(biasTensor);
            } else {
                Adds(xTensor, yTensor, ZERO, this->numLastDim);
            }
            
            if (this->isXOut) {
                auto xOutTensor = rowOutQue.template AllocTensor<T>();
                PipeBarrier<PIPE_V>();
                Cast(xOutTensor, xTensor, RoundMode::CAST_RINT, this->numLastDimAligned);
                rowOutQue.template EnQue<T>(xOutTensor);
                auto xOut = rowOutQue.template DeQue<T>();

                DataCopyEx(this->xGm[gm_offset], xOut, tensor_local, this->numLastDim);

                rowOutQue.FreeTensor(xOut);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void precision_compute_single_row(uint32_t gm_offset)
    {
        LocalTensor<float> tmpTensors = tmpBuf.Get<float>();

        LocalTensor<float> xTensor = tmpTensors[0];
        LocalTensor<float> tmpTensor = tmpTensors[this->numLastDimAligned];
        LocalTensor<float> constsTensor = tmpTensors[this->numLastDimAligned * 2];

        // CopyIn workspace beta gamma
        LocalTensor<T> scales01In = rowInQue.template AllocTensor<T>();
        LocalTensor<T> gammaLocal = constsTensor.ReinterpretCast<T>()[0];
        LocalTensor<T> betaLocal = constsTensor.ReinterpretCast<T>()[this->numLastDimAligned];
        LocalTensor<T> tensor_local = tensor_buf.Get<T>();

        DataCopyEx(gammaLocal, this->gammaGm, tensor_local, this->numLastDim);  //  tensor_local --> 3*32 t1 =ten[0];
        PipeBarrier<PIPE_V>();
        DataCopyEx(betaLocal, this->betaGm, tensor_local, this->numLastDim);
        PipeBarrier<PIPE_V>();
        DataCopyEx(scales01In, scales1Gm, tensor_local, this->numLastDim);
        PipeBarrier<PIPE_V>();

        event_t eventMTE2V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventMTE2V);
        WaitFlag<HardEvent::MTE2_V>(eventMTE2V);

        Muls(tmpTensor, xTensor, this->aveNum, this->numLastDim);        // x / N
        float aveLocalTemp = ReduceSumFP32(tmpTensor, this->numLastDim); // E(X)
        event_t eventSV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eventSV);
        WaitFlag<HardEvent::S_V>(eventSV);
        Adds(xTensor, xTensor, -1 * aveLocalTemp, this->numLastDim); // x - E(X)
        PipeBarrier<PIPE_V>();
        Mul(tmpTensor, xTensor, xTensor, this->numLastDim); // (x - E(X)) ** 2
        PipeBarrier<PIPE_V>();
        Muls(tmpTensor, tmpTensor, this->aveNum, this->numLastDim); //  ((x - E(X)) ** 2) / N
        PipeBarrier<PIPE_V>();
        float varLocalTemp = ReduceSumFP32(tmpTensor, this->numLastDim); // Var(x)
        PipeBarrier<PIPE_V>();
        float rstdLocalTemp = 1 / sqrt(varLocalTemp + this->eps); // rstd = 1 / Sqrt(Var(x) + this->eps)
        event_t eventSV1 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eventSV1);
        WaitFlag<HardEvent::S_V>(eventSV1);
        Muls(xTensor, xTensor, rstdLocalTemp, this->numLastDim); // (x - E(X)) * rstd

        rowInQue.EnQue(scales01In);
        auto scales01Tensor = rowInQue.template DeQue<T>();

        if constexpr (is_same<T, float>::value) {
            Adds(tmpTensor, gammaLocal, ZERO, this->numLastDim);
        } else {
            Cast(tmpTensor, gammaLocal, RoundMode::CAST_NONE, this->numLastDimAligned);
        }
        PipeBarrier<PIPE_V>();
        Mul(xTensor, xTensor, tmpTensor, this->numLastDim);                    // xTensor <-- (x - E(X)) * rstd * gamma

        PipeBarrier<PIPE_V>();
        if constexpr (is_same<T, float>::value) {
            Adds(tmpTensor, betaLocal, ZERO, this->numLastDim);
        } else {
            Cast(tmpTensor, betaLocal, RoundMode::CAST_NONE, this->numLastDimAligned);
        }
        PipeBarrier<PIPE_V>();
        Add(xTensor, xTensor, tmpTensor, this->numLastDim); // xTensor <-- (x - E(X)) * rstd * gamma + beta
        PipeBarrier<PIPE_V>();

        CopyOutLayernormRes(gm_offset);
        PipeBarrier<PIPE_V>();

        if constexpr (is_same<T, float>::value) {
            Adds(tmpTensor, scales01Tensor, ZERO, this->numLastDim);
        } else {
            Cast(tmpTensor, scales01Tensor, RoundMode::CAST_NONE, this->numLastDimAligned);
        }
        rowInQue.FreeTensor(scales01Tensor);

        LocalTensor<T> offsets01In;
        if (isZeroPoint1Exist) {
            offsets01In = rowInQue.template AllocTensor<T>();
            DataCopyEx(offsets01In, zeroPoints1Gm, tensor_local, this->numLastDim);
            
            SetFlag<HardEvent::MTE2_V>(eventMTE2V);
            WaitFlag<HardEvent::MTE2_V>(eventMTE2V);
        }

        Mul(constsTensor, xTensor, tmpTensor, this->numLastDim); // constsTensor <-- ((x - E(X)) * rstd * gamma + beta) * scales
        PipeBarrier<PIPE_V>();

        if (isZeroPoint1Exist) {
            rowInQue.EnQue(offsets01In);
            auto offsets01Local = rowInQue.template DeQue<T>();
            if constexpr (is_same<T, float>::value) {
                Adds(tmpTensor, offsets01Local, ZERO, this->numLastDim);
            } else {
                Cast(tmpTensor, offsets01Local, RoundMode::CAST_NONE, this->numLastDimAligned);
            }
            
            PipeBarrier<PIPE_V>();
            rowInQue.FreeTensor(offsets01Local);
            Add(constsTensor, constsTensor, tmpTensor, this->numLastDim);
            PipeBarrier<PIPE_V>();
        }

        LocalTensor<int8_t> y1Local = quantizeOutQue.template AllocTensor<int8_t>();
        LocalTensor<int8_t> tensor_localY = tensor_buf.Get<int8_t>();
        Cast(constsTensor.ReinterpretCast<int32_t>(), constsTensor, RoundMode::CAST_RINT, this->numLastDimAligned);
        PipeBarrier<PIPE_V>();
        SetDeqScale((half)1.000000e+00f);
        PipeBarrier<PIPE_V>();
        Cast(
            constsTensor.ReinterpretCast<half>(), constsTensor.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE,
            this->numLastDimAligned);
        PipeBarrier<PIPE_V>();
        Cast(y1Local, constsTensor.ReinterpretCast<half>(), RoundMode::CAST_TRUNC, this->numLastDimAligned);
        quantizeOutQue.EnQue(y1Local);
        auto y1Out = quantizeOutQue.template DeQue<int8_t>();
        DataCopyEx(this->y1Gm[gm_offset], y1Out, tensor_localY, this->numLastDim);
        event_t eventMTE3V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(eventMTE3V);
        WaitFlag<HardEvent::MTE3_V>(eventMTE3V);
        quantizeOutQue.FreeTensor(y1Out);

        // quantize2
        LocalTensor<T> scales2In = rowInQue.template AllocTensor<T>();
        DataCopyEx(scales2In, scales2Gm, tensor_local, this->numLastDim);
        SetFlag<HardEvent::MTE2_V>(eventMTE2V);
        WaitFlag<HardEvent::MTE2_V>(eventMTE2V);
        LocalTensor<T> offsets2Tensor;
        if (isZeroPoint2Exist) {
            offsets2Tensor = rowOutQue.template AllocTensor<T>();
            DataCopyEx(offsets2Tensor, zeroPoints2Gm, tensor_local, this->numLastDim);
            SetFlag<HardEvent::MTE2_V>(eventMTE2V);
            WaitFlag<HardEvent::MTE2_V>(eventMTE2V);
        }
        rowInQue.EnQue(scales2In);
        auto scales2Tensor = rowInQue.template DeQue<T>();

        if constexpr (is_same<T, float>::value) {
            Adds(constsTensor, scales2Tensor, ZERO, this->numLastDim);
        } else {
            Cast(constsTensor, scales2Tensor, RoundMode::CAST_NONE, this->numLastDimAligned);
        }
        
        if (isZeroPoint2Exist) {
            if constexpr (is_same<T, float>::value) {
                Adds(tmpTensor, offsets2Tensor, ZERO, this->numLastDim);
            } else {
                Cast(tmpTensor, offsets2Tensor, RoundMode::CAST_NONE, this->numLastDimAligned);
            }
            
            rowOutQue.FreeTensor(offsets2Tensor);
        }
        PipeBarrier<PIPE_V>();
        rowInQue.FreeTensor(scales2Tensor);

        PipeBarrier<PIPE_V>();
        Mul(constsTensor, xTensor, constsTensor, this->numLastDim); // ((x - E(X)) * rstd * gamma + beta) * scales
        PipeBarrier<PIPE_V>();
        if (isZeroPoint2Exist) {
            Add(constsTensor, constsTensor, tmpTensor, this->numLastDim);
            PipeBarrier<PIPE_V>();
        }

        LocalTensor<int8_t> y2Local = quantizeOutQue.template AllocTensor<int8_t>();
        Cast(constsTensor.ReinterpretCast<int32_t>(), constsTensor, RoundMode::CAST_RINT, this->numLastDimAligned);
        PipeBarrier<PIPE_V>();
        SetDeqScale((half)1.000000e+00f);
        PipeBarrier<PIPE_V>();
        Cast(
            constsTensor.ReinterpretCast<half>(), constsTensor.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE,
            this->numLastDimAligned);
        PipeBarrier<PIPE_V>();
        Cast(y2Local, constsTensor.ReinterpretCast<half>(), RoundMode::CAST_TRUNC, this->numLastDimAligned);
        quantizeOutQue.EnQue(y2Local);
        auto y2Out = quantizeOutQue.template DeQue<int8_t>();
        event_t eventVMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventVMTE3);
        WaitFlag<HardEvent::V_MTE3>(eventVMTE3);
        DataCopyEx(this->y2Gm[gm_offset], y2Out, tensor_localY, this->numLastDim);
        event_t eventMTE3V1 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(eventMTE3V1);
        WaitFlag<HardEvent::MTE3_V>(eventMTE3V1);
        quantizeOutQue.FreeTensor(y2Out);
    }

    __aicore__ inline void CopyOutLayernormRes(uint32_t gm_offset)
    {
        if (!layernormExist) return;

        LocalTensor<float> tmpTensors = tmpBuf.Get<float>();
        LocalTensor<float> xTensor = tmpTensors[0];
        LocalTensor<T> resLocal = rowOutQue.template AllocTensor<T>();
        LocalTensor<T> tensor_local = tensor_buf.Get<T>();

        if constexpr (is_same<T, float>::value) {
            Adds(resLocal, xTensor, 0.0f, this->numLastDim);
        } else if constexpr (is_same<T, half>::value) {
            Cast(resLocal, xTensor, RoundMode::CAST_NONE, this->numLastDimAligned);
        } else{
            Cast(resLocal, xTensor, RoundMode::CAST_RINT, this->numLastDimAligned);
        }
        PipeBarrier<PIPE_V>();
        rowOutQue.template EnQue<T>(resLocal);
        LocalTensor<T> resDeq = rowOutQue.template DeQue<T>();
        DataCopyEx(this->layernormGm[gm_offset], resDeq, tensor_local, this->numLastDim);
        rowOutQue.FreeTensor(resDeq);
    }

private:
    TPipe* Ppipe = nullptr;
    TQue<QuePosition::VECIN, BUFFER_NUM> rowInQue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> rowOutQue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> quantizeOutQue;

    TBuf<TPosition::VECCALC> tmpBuf;
    TBuf<TPosition::VECCALC> tensor_buf;

    GlobalTensor<T> scales1Gm;
    GlobalTensor<T> scales2Gm;
    GlobalTensor<T> zeroPoints1Gm;
    GlobalTensor<T> zeroPoints2Gm;
    GlobalTensor<T> layernormGm;

    GlobalTensor<float> workspaceGm;

    bool isZeroPoint1Exist;
    bool isZeroPoint2Exist;
    bool layernormExist;
};

template <typename T, int TILING_KEY, int BUFFER_NUM = 1>
class KernelAddLayerNormSoleStaticQuantSingleRow : public KernelAddLayerNormQuantBase<T, TILING_KEY, BUFFER_NUM> {
public:
    __aicore__ inline KernelAddLayerNormSoleStaticQuantSingleRow(TPipe* pipe)
    {
        Ppipe = pipe;
    }

    __aicore__ inline void Init(
        __gm__ uint8_t* x1, __gm__ uint8_t* x2, __gm__ uint8_t* gamma, __gm__ uint8_t* beta, __gm__ uint8_t* bias,
        __gm__ uint8_t* scales, __gm__ uint8_t* fakeScale, __gm__ uint8_t* offsets, __gm__ uint8_t* fakeOffsets,
        __gm__ uint8_t* y, __gm__ uint8_t* fakeY, __gm__ uint8_t* x, __gm__ uint8_t* layernormRes, __gm__ uint8_t* fakeOut1, __gm__ uint8_t* fakeOut2,
        __gm__ uint8_t* workspace, const AddLayerNormQuantTilingData* tiling)
    {
        this->InitBaseParams(tiling);
        this->InitInGlobalTensors(x1, x2, gamma, beta, bias);
        this->InitOutGlobalTensors(y, fakeY, x);
        if(layernormRes == nullptr){
            // 不输出layernormRes，走v1
            layernormExist = false;
        }else{
            layernormExist = true;
            layernormGm.SetGlobalBuffer((__gm__ T*)(layernormRes) + block_idx * this->gmOffset_);
        }

        isOffsetExist = tiling->scaleOffsetMode % 100 >= 10;

        scalesGm.SetGlobalBuffer((__gm__ T*)scales);
        offsetsGm.SetGlobalBuffer((__gm__ T*)offsets);
        workspaceGm.SetGlobalBuffer((__gm__ float*)workspace + block_idx * 2 * this->numLastDim);

        // single row  11520 * 21
        Ppipe->InitBuffer(rowInQue, BUFFER_NUM, this->numLastDimAligned * sizeof(T));
        Ppipe->InitBuffer(rowOutQue, BUFFER_NUM, this->numLastDimAligned * sizeof(T));
        Ppipe->InitBuffer(quantizeOutQue, BUFFER_NUM, this->numLastDimAligned * sizeof(int8_t));
#if __CCE_AICORE__ == 220
        Ppipe->InitBuffer(tensor_buf, 0);
#else
        Ppipe->InitBuffer(tensor_buf, 32);
#endif
        Ppipe->InitBuffer(tmpBuf, 3 * this->numLastDimAligned * sizeof(float));
        Ppipe->InitBuffer(gammaBetaBuf, 2 * this->numLastDimAligned * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        CopyInBetaGammaBias();
        for (int32_t row_idx = 0; row_idx < this->rowWork; ++row_idx) {
            CopyInAddSingleRow(row_idx);
            precision_compute_single_row(row_idx);
        }
    }

private:
    __aicore__ inline void CopyInAddSingleRow(int32_t row_idx)
    {
        LocalTensor<float> tmpTensors = tmpBuf.Get<float>();

        LocalTensor<T> x1x2In = tmpTensors.ReinterpretCast<T>()[0];
        LocalTensor<T> x1In = x1x2In[0];
        LocalTensor<T> x2In = x1x2In[this->numLastDimAligned];

        LocalTensor<T> tensor_local = tensor_buf.Get<T>();
        uint32_t gm_offset = row_idx * this->numLastDim;
        DataCopyEx(x1In, this->x1Gm[gm_offset], tensor_local, this->numLastDim);
        DataCopyEx(x2In, this->x2Gm[gm_offset], tensor_local, this->numLastDim);
        event_t eventMTE2V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventMTE2V);
        WaitFlag<HardEvent::MTE2_V>(eventMTE2V);

        LocalTensor<T> biasIn;
        if constexpr (IS_BIAS_ELEWISE || IS_BIAS_BROADCAST) {
            biasIn = rowInQue.template AllocTensor<T>();
            if constexpr (IS_BIAS_ELEWISE) {
                DataCopyEx(biasIn, this->biasGm[gm_offset], tensor_local, this->numLastDim);
            } else {
                DataCopyEx(biasIn, this->biasGm, tensor_local, this->numLastDim);
            }
        }

        SetFlag<HardEvent::MTE2_V>(eventMTE2V);
        WaitFlag<HardEvent::MTE2_V>(eventMTE2V);
        

        if constexpr (is_same<float, T>::value) {
            LocalTensor<float> x1Fp32 = tmpTensors[0];
            LocalTensor<float> x2Fp32 = tmpTensors[this->numLastDimAligned];
            Add(x1Fp32, x1Fp32, x2Fp32, this->numLastDim);
            PipeBarrier<PIPE_V>();
            if constexpr (IS_BIAS_ELEWISE || IS_BIAS_BROADCAST) {
                rowInQue.EnQue(biasIn);
                auto biasTensor = rowInQue.template DeQue<T>();
                Add(x1Fp32, x1Fp32, biasTensor, this->numLastDim);
                PipeBarrier<PIPE_V>();
                rowInQue.FreeTensor(biasTensor);
            }
            if (this->isXOut) {
                auto xOutTensor = rowOutQue.template AllocTensor<T>();
                Adds(xOutTensor, x1Fp32, ZERO, this->numLastDim);
                rowOutQue.template EnQue<T>(xOutTensor);
                auto xOut = rowOutQue.template DeQue<T>(); // set-wait
                DataCopyEx(this->xGm[gm_offset], xOut, tensor_local, this->numLastDim);
                event_t eventMTE3V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
                SetFlag<HardEvent::MTE3_V>(eventMTE3V);
                WaitFlag<HardEvent::MTE3_V>(eventMTE3V);
                rowOutQue.FreeTensor(xOut);
            }
            // DumpTensor(this->xGm[gm_offset], 10013, 10);
        } else {
            LocalTensor<float> xTensor = tmpTensors[0];
            LocalTensor<float> yTensor = tmpTensors[this->numLastDimAligned];
            LocalTensor<float> zTensor = tmpTensors[this->numLastDimAligned * 2];

            Cast(yTensor, x1In, RoundMode::CAST_NONE, this->numLastDimAligned);
            Cast(zTensor, x2In, RoundMode::CAST_NONE, this->numLastDimAligned);
            PipeBarrier<PIPE_V>();
            Add(yTensor, yTensor, zTensor, this->numLastDim);
            PipeBarrier<PIPE_V>();
            if constexpr (IS_BIAS_ELEWISE || IS_BIAS_BROADCAST) {
                rowInQue.EnQue(biasIn);
                auto biasTensor = rowInQue.template DeQue<T>();
                Cast(xTensor, biasTensor, RoundMode::CAST_NONE, this->numLastDimAligned);
                PipeBarrier<PIPE_V>();
                Add(xTensor, xTensor, yTensor, this->numLastDim);
                rowInQue.FreeTensor(biasTensor);
            }  else {
                Add(xTensor, yTensor, zTensor, this->numLastDim);
            }
            if (this->isXOut) {
                auto xOutTensor = rowOutQue.template AllocTensor<T>();
                PipeBarrier<PIPE_V>();
                Cast(xOutTensor, xTensor, RoundMode::CAST_RINT, this->numLastDimAligned);
                rowOutQue.template EnQue<T>(xOutTensor);
                auto xOut = rowOutQue.template DeQue<T>();

                DataCopyEx(this->xGm[gm_offset], xOut, tensor_local, this->numLastDim);
                event_t eventMTE3V1 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
                SetFlag<HardEvent::MTE3_V>(eventMTE3V1);
                WaitFlag<HardEvent::MTE3_V>(eventMTE3V1);
                rowOutQue.FreeTensor(xOut);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void precision_compute_single_row(int32_t row_idx)
    {
        LocalTensor<float> tmpTensors = tmpBuf.Get<float>();
        LocalTensor<T> gammaBetaTensor = gammaBetaBuf.Get<T>();

        LocalTensor<float> xTensor = tmpTensors[0];
        LocalTensor<float> tmpTensor = tmpTensors[this->numLastDimAligned];
        LocalTensor<T> gammaTensor = gammaBetaTensor[0];
        LocalTensor<T> betaTensor = gammaBetaTensor[this->numLastDimAligned];
        LocalTensor<T> tensor_local = tensor_buf.Get<T>();

        Muls(tmpTensor, xTensor, this->aveNum, this->numLastDim);
        PipeBarrier<PIPE_V>();
        float aveLocalTemp = ReduceSumFP32(tmpTensor, this->numLastDim);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        Adds(xTensor, xTensor, -1 * aveLocalTemp, this->numLastDim); // x - E(x)
        PipeBarrier<PIPE_V>();
        Mul(tmpTensor, xTensor, xTensor, this->numLastDim);  // (x - E(x)) ^ 2
        PipeBarrier<PIPE_V>();
        Muls(tmpTensor, tmpTensor, this->aveNum, this->numLastDim);  // (x - E(x)) ^ 2 / n
        PipeBarrier<PIPE_V>();
        float varLocalTemp = ReduceSumFP32(tmpTensor, this->numLastDim);
        float rstdLocalTemp = 1 / sqrt(varLocalTemp + this->eps);  
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        Muls(xTensor, xTensor, rstdLocalTemp, this->numLastDim);
        PipeBarrier<PIPE_V>();
        
        // printf("xTensor=======%x\n", xTensor.GetPhyAddr());
        // DumpTensor(xTensor, 1999, 10);

        CastToFloat<T>(tmpTensor, gammaTensor, this->numLastDimAligned);
        
        Mul(xTensor, tmpTensor, xTensor, this->numLastDim);
        PipeBarrier<PIPE_V>();
        CastToFloat<T>(tmpTensor, betaTensor, this->numLastDimAligned);
        PipeBarrier<PIPE_V>();
        Add(xTensor, tmpTensor, xTensor, this->numLastDim);

        // DumpTensor(xTensor, 3000, this->numLastDim);

        uint32_t gm_offset = row_idx * this->numLastDim;
        CopyOutLayernormRes(gm_offset);
        event_t eventMTE3MTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
        SetFlag<HardEvent::MTE3_MTE2>(eventMTE3MTE2);
        WaitFlag<HardEvent::MTE3_MTE2>(eventMTE3MTE2);
        
        PipeBarrier<PIPE_V>();

        LocalTensor<T> inTensor = rowOutQue.template AllocTensor<T>();
        DataCopyEx(inTensor, scalesGm, tensor_local, this->numLastDim);
        event_t eventMTE2V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventMTE2V);
        WaitFlag<HardEvent::MTE2_V>(eventMTE2V);

        CastToFloat<T>(tmpTensor, inTensor, this->numLastDimAligned);
        PipeBarrier<PIPE_V>();

        Mul(xTensor, xTensor, tmpTensor, this->numLastDim);
        PipeBarrier<PIPE_V>();

        // DumpTensor(tmpTensor, 3001, this->numLastDim);

        event_t eventVMTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        if (isOffsetExist) {
            SetFlag<HardEvent::V_MTE2>(eventVMTE2);
            WaitFlag<HardEvent::V_MTE2>(eventVMTE2);
            DataCopyEx(inTensor, offsetsGm, tensor_local, this->numLastDim);

            event_t eventMTE2V1 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
            SetFlag<HardEvent::MTE2_V>(eventMTE2V1);
            WaitFlag<HardEvent::MTE2_V>(eventMTE2V1);
            // Cast(tmpTensor, inTensor, RoundMode::CAST_NONE, this->numLastDimAligned);// cast
            CastToFloat<T>(tmpTensor, inTensor, this->numLastDimAligned);
            PipeBarrier<PIPE_V>();
            Add(xTensor, xTensor, tmpTensor, this->numLastDim);
            PipeBarrier<PIPE_V>();
        }
        rowOutQue.FreeTensor(inTensor);

        // DumpTensor(tmpTensor, 3002, this->numLastDim);

        LocalTensor<int8_t> yLocal = quantizeOutQue.template AllocTensor<int8_t>();
        LocalTensor<int8_t> tensor_localY = tensor_buf.Get<int8_t>();

        Cast(xTensor.ReinterpretCast<int32_t>(), xTensor, RoundMode::CAST_RINT, this->numLastDimAligned);
        PipeBarrier<PIPE_V>();
        SetDeqScale((half)1.000000e+00f);
        PipeBarrier<PIPE_V>();
        Cast(
            xTensor.ReinterpretCast<half>(), xTensor.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE,
            this->numLastDimAligned);
        PipeBarrier<PIPE_V>();
        Cast(yLocal, xTensor.ReinterpretCast<half>(), RoundMode::CAST_TRUNC, this->numLastDimAligned);
        quantizeOutQue.EnQue(yLocal);
        auto yOut = quantizeOutQue.template DeQue<int8_t>();
        DataCopyEx(this->y1Gm[row_idx * this->numLastDim], yOut, tensor_localY, this->numLastDim);
        quantizeOutQue.FreeTensor(yOut);
    }

    __aicore__ inline void CopyInBetaGammaBias()
    {
        LocalTensor<T> gammaBetaTensor = gammaBetaBuf.Get<T>();

        LocalTensor<T> gammaIn = gammaBetaTensor[0];
        LocalTensor<T> betaIn = gammaBetaTensor[this->numLastDimAligned];
        LocalTensor<T> tensor_local = tensor_buf.Get<T>();

        DataCopyEx(gammaIn, this->gammaGm, tensor_local, this->numLastDim);
        DataCopyEx(betaIn, this->betaGm, tensor_local, this->numLastDim);

        event_t eventMTE2V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventMTE2V);
        WaitFlag<HardEvent::MTE2_V>(eventMTE2V);
    }

    __aicore__ inline void CopyOutLayernormRes(uint32_t gm_offset)
    {
        if (!layernormExist) return;

        LocalTensor<float> tmpTensors = tmpBuf.Get<float>();
        LocalTensor<float> xTensor = tmpTensors[0];
        LocalTensor<T> resLocal = rowOutQue.template AllocTensor<T>();
        LocalTensor<T> tensor_local = tensor_buf.Get<T>();

        PipeBarrier<PIPE_ALL>();

        if constexpr (is_same<T, float>::value) {
            Adds(resLocal, xTensor, 0.0f, this->numLastDim);
        } else if constexpr (is_same<T, half>::value){
            Cast(resLocal, xTensor, RoundMode::CAST_NONE, this->numLastDimAligned);
        } else {
            Cast(resLocal, xTensor, RoundMode::CAST_RINT, this->numLastDimAligned);
        }

        PipeBarrier<PIPE_ALL>();
        rowOutQue.template EnQue<T>(resLocal);
        LocalTensor<T> resDeq = rowOutQue.template DeQue<T>();
        DataCopyEx(this->layernormGm[gm_offset], resDeq, tensor_local, this->numLastDim);
        rowOutQue.FreeTensor(resDeq);
    }

private:
    TPipe* Ppipe = nullptr;
    TQue<QuePosition::VECIN, BUFFER_NUM> rowInQue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> rowOutQue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> quantizeOutQue;

    TBuf<TPosition::VECCALC> tmpBuf;
    TBuf<TPosition::VECCALC> gammaBetaBuf;
    TBuf<TPosition::VECCALC> tensor_buf;

    GlobalTensor<T> scalesGm;
    GlobalTensor<T> offsetsGm;
    GlobalTensor<T> layernormGm;

    GlobalTensor<float> workspaceGm;

    bool isOffsetExist;
    bool layernormExist;
};

#endif // __ADD_LAYER_NORM_STATIC_QUANT_SINGLE_ROW_KERNEL_H_
