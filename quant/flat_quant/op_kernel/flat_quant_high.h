/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file flat_quant_high.h
 * \brief
 */
#ifndef FLAT_QUANT_HIGH_H
#define FLAT_QUANT_HIGH_H

#include <cmath>
#include "tensor_utils.h"

namespace FlatQuantNS {
template <typename T>
class FlatQuantHigh {
public:
    aifunc FlatQuantHigh(){}
    aifunc void Init(GM_ADDR xmtx_, GM_ADDR p1mtx_, GM_ADDR p2mtx_, GM_ADDR out_, GM_ADDR qscale_, GM_ADDR workspace_, const FlatQuantTilingData* tilingData){
        shape.M = tilingData->M;
        shape.N = tilingData->N;
        shape.K = tilingData->K;
        shape.clipRatio = tilingData->clipRatio;
        tiling();

        xGM.SetGlobalBuffer((__gm__ T *)xmtx_);
        p1GM.SetGlobalBuffer((__gm__ T *)p1mtx_);
        p2GM.SetGlobalBuffer((__gm__ T *)p2mtx_);
        outGM.SetGlobalBuffer((__gm__ int4b_t *)out_);
        qscaleGM.SetGlobalBuffer((__gm__ float *)qscale_);
        x1GM.SetGlobalBuffer((__gm__ T *)workspace_);
        x2GM.SetGlobalBuffer((__gm__ float *)workspace_ + shape.K * shape.Mceil * shape.N * sizeof(T) / sizeof(float));

        pipe.InitBuffer(bufQueue, UB_SIZE);
        xTensor = bufQueue.Get<float>();
        qscaleTensor = xTensor[DATA_COUNT];
        yTensor = qscaleTensor[SCALE_COUNT].template ReinterpretCast<half>();
        outTensor = yTensor.template ReinterpretCast<int4b_t>();
        absTensor = yTensor[DATA_COUNT];
        maxTensor = absTensor[DATA_COUNT];

        eventIdVToS = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
        eventIdVToMte2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE2));
        eventIdMte2ToV = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
        eventIdVToMte3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
        eventIdMte3ToV = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_V));
        eventIdMte3ToS = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_S));
    }

    aifunc void tiling(){
        int aivNum = GetBlockNum() * 2;
        int k_per_core = ((shape.K + aivNum - 1) / aivNum + K_PER_VEC - 1) / (K_PER_VEC) * (K_PER_VEC);
        shape.K1 = k_per_core * GetBlockIdx();  // vector blk idx is 0~40
        shape.K2 = ((k_per_core + shape.K1) > shape.K) ? shape.K : (k_per_core + shape.K1);
        shape.Mceil = (shape.M + CEIL_SIZE - 1) / CEIL_SIZE * CEIL_SIZE;
        shape.Nceil = (shape.M + CEIL_SIZE - 1) / CEIL_SIZE * CEIL_SIZE;
        shape.splitRow = DATA_COUNT / shape.Nceil / CEIL_SIZE * CEIL_SIZE;
        shape.splitCount = (shape.Mceil + shape.splitRow - 1) / shape.splitRow;
    }

    aifunc void Process(){
        Duplicate<float>(xTensor, (T)0, DATA_COUNT);
        Duplicate<half>(absTensor, (half)0, DATA_COUNT);
        Duplicate<half>(maxTensor, (half)0, BASE_SIZE);
        Duplicate<float>(qscaleTensor, (float)0, SCALE_COUNT);
        PipeBarrier<PIPE_V>();
        
        int scaleK = shape.K1;
        int k = shape.K1;
        int subBlockIdx = GetSubBlockIdx();
        for (int startK = shape.K1; startK < shape.K2; startK += K_PER_VEC) {
            int endK = startK + K_PER_VEC > shape.K2 ? shape.K2 : startK + K_PER_VEC;
            ProcessHighK(startK, endK - startK);
            while (k < endK) {
                SplitQuant(k, scaleK);
                k ++;
            }
            if (k == shape.K2 || k == scaleK + SCALE_COUNT) {
                CopyOutQuant(scaleK, k - scaleK);
                scaleK = k;
            }
        }
    }

    aifunc void CopyOutQuant(int32_t scaleK, int32_t scaleCount){
        SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(scaleCount * sizeof(float)), 0, 0, 0};
        DataCopyPad(qscaleGM[scaleK], qscaleTensor, copyParams);
        SetFlag<HardEvent::MTE3_S>(eventIdMte3ToS);
        WaitFlag<HardEvent::MTE3_S>(eventIdMte3ToS);
    }

    aifunc void SplitQuant(int k, int scaleK){
        float maxValue = 0.0f;
        ComputeMaxValue(k, maxValue);

        qscaleTensor.SetValue(k - scaleK, maxValue * shape.clipRatio / NUM_FLOAT_SEVEN);
        float maxValueFloat = maxValue != 0 ? ((NUM_FLOAT_SEVEN / shape.clipRatio) / maxValue) : NUM_FLOAT_SEVEN;
        for (int32_t rowIdx = 0; rowIdx < shape.M; rowIdx += shape.splitRow) {
            int32_t rowNum = (shape.M - rowIdx < shape.splitRow) ? shape.M - rowIdx : shape.splitRow;
            int32_t rowNumCeil = (shape.Mceil - rowIdx < shape.splitRow) ? shape.Mceil - rowIdx : shape.splitRow;
            int32_t realCount = rowNum * shape.N;

            DataCopy(xTensor, x2GM[k * shape.Mceil * shape.N + rowIdx * shape.N], rowNumCeil * shape.N);
            SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
            WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
            Cast(xTensor.template ReinterpretCast<half>(), xTensor, RoundMode::CAST_RINT, realCount);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
            WaitFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
            Muls(yTensor, xTensor.template ReinterpretCast<half>(), static_cast<half>(maxValueFloat), realCount);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(eventIdVToMte2);
            WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2);
            Cast(outTensor, yTensor, RoundMode::CAST_NONE, realCount);
            SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            DataCopyExtParams copyParams{1, (uint32_t)(realCount) / DOUBLE, 0, 0, 0};
            DataCopyPad(outGM[k * shape.M * shape.N + rowIdx * shape.N], outTensor, copyParams);
        }
    }

    aifunc void ComputeMaxValue(int k, float &maxValue){
        for (int32_t rowIdx = 0; rowIdx < shape.Mceil; rowIdx += shape.splitRow) {
            int32_t rowNum = (shape.M - rowIdx < shape.splitRow) ? shape.M - rowIdx : shape.splitRow;
            int32_t rowNumCeil = (shape.Mceil - rowIdx < shape.splitRow) ? shape.Mceil - rowIdx : shape.splitRow;
            DataCopy(xTensor, x2GM[k * shape.Mceil * shape.N + rowIdx * shape.N], rowNumCeil * shape.N);
            SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
            WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
            Cast(xTensor.template ReinterpretCast<half>(), xTensor, RoundMode::CAST_RINT, rowNum * shape.N);
            PipeBarrier<PIPE_V>();
            Abs(absTensor, xTensor.template ReinterpretCast<half>(), rowNum * shape.N);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(eventIdVToMte2);
            WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2);

            CalReduceMax(absTensor, maxTensor, rowNumCeil * shape.Nceil, eventIdVToS);
            float tmpMax = static_cast<float>(absTensor.GetValue(0));
            if (tmpMax != tmpMax) {
                // NaN
                maxValue = tmpMax;
            } else {
                maxValue = tmpMax > maxValue ? tmpMax : maxValue;
            }
        }
    }

    aifunc void ProcessHighK(int k, int batch){
        matmulR.SetSingleShape(batch * shape.M, shape.N, shape.N);
        matmulR.SetTensorA(xGM[k * shape.M * shape.N], false);
        matmulR.SetTensorB(p2GM, false);
        matmulR.IterateAll(x1GM[k * shape.M * shape.N], false);

        matmulL.SetTensorA(p1GM, false);
        int bOffset = k * shape.M * shape.N;
        int cOffset = k * shape.Mceil * shape.N;
        for (int i = 0;i < batch;i ++) {
            matmulL.SetTensorB(x1GM[bOffset], false);
            matmulL.IterateAll(x2GM[cOffset], false);
            bOffset += shape.M * shape.N;
            cOffset += shape.Mceil * shape.N;
        }
    }

public:
    TPipe pipe;
    matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, T>,
        matmul::MatmulType<TPosition::GM, CubeFormat::ND, T>, matmul::MatmulType<TPosition::GM, CubeFormat::ND, T>,
        matmul::MatmulType<TPosition::GM, CubeFormat::ND, T>, MDL_CFG>
        matmulR;

    matmul::Matmul<matmul::MatmulType<TPosition::GM, CubeFormat::ND, T>,
        matmul::MatmulType<TPosition::GM, CubeFormat::ND, T>, matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
        matmul::MatmulType<TPosition::GM, CubeFormat::ND, T>, MDL_CFG>
        matmulL;

private:
    FlatQuantShapeInfo shape;
    GlobalTensor<T> xGM;
    GlobalTensor<T> p1GM;
    GlobalTensor<T> p2GM;
    GlobalTensor<int4b_t> outGM;
    GlobalTensor<float> qscaleGM;
    GlobalTensor<T> x1GM;
    GlobalTensor<float> x2GM;

    TBuf<QuePosition::VECCALC> bufQueue;

    LocalTensor<float> xTensor;
    LocalTensor<float> qscaleTensor;
    LocalTensor<half> yTensor;
    LocalTensor<int4b_t> outTensor;
    LocalTensor<half> absTensor;
    LocalTensor<half> maxTensor;

    event_t eventIdVToS;
    event_t eventIdVToMte2;
    event_t eventIdMte2ToV;
    event_t eventIdVToMte3;
    event_t eventIdMte3ToV;
    event_t eventIdMte3ToS;
};
}  // namespace FlatQuantNS

#endif  // FLAT_QUANT_HIGH_H