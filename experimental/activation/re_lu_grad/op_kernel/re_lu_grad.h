/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Shi Xiangyang <@shi-xiangyang225>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file re_lu_grad.h
 * \brief ReLUGrad算子Kernel实现（支持float16/bfloat16/float32）
 *
 * 公式: z = (x > 0) ? y : 0
 * half/bf16: uint8_t selector + Compares + Select, mask=128
 * float: uint8_t selector + Compares + Select, mask=64
 * 使用 TQue 流水线处理大批量, GlobalTensor 全量 offset
 */
#ifndef RE_LU_GRAD_H
#define RE_LU_GRAD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "re_lu_grad_tiling_data.h"
#include "re_lu_grad_tiling_key.h"

namespace NsReLUGrad {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template<typename T>
class ReLUGrad {
public:
    __aicore__ inline ReLUGrad() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const ReLUGradTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline uint64_t GetInputIndex(uint64_t outIndex, const uint64_t* strides);

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> xQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> yQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> zQueue;
    TBuf<QuePosition::VECCALC> tmpBuf0;

    TBuf<QuePosition::VECCALC> bufXFloat;
    TBuf<QuePosition::VECCALC> bufYFloat;
    TBuf<QuePosition::VECCALC> bufZFloat;

    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;
    GlobalTensor<T> zGm;

    uint64_t totalLength;
    uint64_t globalOffset;
    uint64_t coreDataNum;
    uint64_t tileNum;
    uint64_t ubPartDataNum;
    uint64_t tailDataNum;
    uint64_t processDataNum;
    bool broadcastMode;
    uint64_t dimNum;
    uint64_t xElementNum;
    uint64_t yElementNum;
    uint64_t outShape[8];
    uint64_t xStrides[8];
    uint64_t yStrides[8];
};

template<typename T>
__aicore__ inline void ReLUGrad<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const ReLUGradTilingData* tilingData)
{
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
    uint64_t coreIdx = AscendC::GetBlockIdx();
    this->totalLength = tilingData->totalLength;
    this->ubPartDataNum = tilingData->ubPartDataNum;
    this->broadcastMode = (tilingData->broadcastMode != 0);
    this->dimNum = tilingData->dimNum;
    this->xElementNum = tilingData->xElementNum;
    this->yElementNum = tilingData->yElementNum;
    for (uint32_t i = 0; i < 8; ++i) {
        this->outShape[i] = tilingData->outShape[i];
        this->xStrides[i] = tilingData->xStrides[i];
        this->yStrides[i] = tilingData->yStrides[i];
    }

    if (tilingData->tailBlockNum > 0) {
        if (coreIdx < tilingData->tailBlockNum) {
            this->coreDataNum = tilingData->bigCoreDataNum;
            this->tileNum = tilingData->bigCoreLoopNum;
            this->tailDataNum = tilingData->bigCoreTailDataNum;
            this->globalOffset = coreIdx * tilingData->bigCoreDataNum;
        } else {
            this->coreDataNum = tilingData->smallCoreDataNum;
            this->tileNum = tilingData->smallCoreLoopNum;
            this->tailDataNum = tilingData->smallCoreTailDataNum;
            this->globalOffset = tilingData->tailBlockNum * tilingData->bigCoreDataNum +
                                 (coreIdx - tilingData->tailBlockNum) * tilingData->smallCoreDataNum;
        }
    } else {
        this->coreDataNum = tilingData->smallCoreDataNum;
        this->tileNum = tilingData->smallCoreLoopNum;
        this->tailDataNum = tilingData->smallCoreTailDataNum;
        this->globalOffset = coreIdx * tilingData->smallCoreDataNum;
    }

    xGm.SetGlobalBuffer((__gm__ T*)x, this->broadcastMode ? this->xElementNum : this->totalLength);
    yGm.SetGlobalBuffer((__gm__ T*)y, this->broadcastMode ? this->yElementNum : this->totalLength);
    zGm.SetGlobalBuffer((__gm__ T*)z, this->totalLength);

    pipe.InitBuffer(xQueue, BUFFER_NUM, this->ubPartDataNum * sizeof(T));
    pipe.InitBuffer(yQueue, BUFFER_NUM, this->ubPartDataNum * sizeof(T));
    pipe.InitBuffer(zQueue, BUFFER_NUM, this->ubPartDataNum * sizeof(T));
    pipe.InitBuffer(tmpBuf0, this->ubPartDataNum * sizeof(uint8_t));

    if constexpr (std::is_same_v<T, bfloat16_t>) {
        pipe.InitBuffer(bufXFloat, this->ubPartDataNum * sizeof(float));
        pipe.InitBuffer(bufYFloat, this->ubPartDataNum * sizeof(float));
        pipe.InitBuffer(bufZFloat, this->ubPartDataNum * sizeof(float));
    }
}

template<typename T>
__aicore__ inline void ReLUGrad<T>::Process()
{
    constexpr bool isIntegerType = std::is_same_v<T, int32_t> || std::is_same_v<T, uint8_t> || std::is_same_v<T, int8_t>;
    if constexpr (isIntegerType) {
        T zero = static_cast<T>(0);
        for (uint64_t i = 0; i < this->coreDataNum; ++i) {
            uint64_t outIndex = this->globalOffset + i;
            T xValue = xGm.GetValue(GetInputIndex(outIndex, this->xStrides));
            T yValue = yGm.GetValue(GetInputIndex(outIndex, this->yStrides));
            zGm.SetValue(outIndex, (xValue > zero) ? yValue : zero);
        }
        return;
    } else if (this->broadcastMode && !std::is_same_v<T, bfloat16_t>) {
        T zero = static_cast<T>(0);
        for (uint64_t i = 0; i < this->coreDataNum; ++i) {
            uint64_t outIndex = this->globalOffset + i;
            T xValue = xGm.GetValue(GetInputIndex(outIndex, this->xStrides));
            T yValue = yGm.GetValue(GetInputIndex(outIndex, this->yStrides));
            zGm.SetValue(outIndex, (static_cast<float>(xValue) > 0.0f) ? yValue : zero);
        }
        return;
    }

    int32_t loopCount = static_cast<int32_t>(this->tileNum);
    for (int32_t i = 0; i < loopCount; ++i) {
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}

template<typename T>
__aicore__ inline uint64_t ReLUGrad<T>::GetInputIndex(uint64_t outIndex, const uint64_t* strides)
{
    uint64_t inputIndex = 0;
    for (int32_t i = static_cast<int32_t>(this->dimNum) - 1; i >= 0; --i) {
        uint64_t coord = outIndex % this->outShape[i];
        outIndex /= this->outShape[i];
        inputIndex += coord * strides[i];
    }
    return inputIndex;
}

template<typename T>
__aicore__ inline void ReLUGrad<T>::CopyIn(int32_t progress)
{
    this->processDataNum = (progress == static_cast<int32_t>(this->tileNum) - 1) ?
                           this->tailDataNum : this->ubPartDataNum;
    uint64_t offset = this->globalOffset + static_cast<uint64_t>(progress) * this->ubPartDataNum;
    LocalTensor<T> xLocal = xQueue.AllocTensor<T>();
    LocalTensor<T> yLocal = yQueue.AllocTensor<T>();
    if (this->broadcastMode) {
        for (uint64_t i = 0; i < this->processDataNum; ++i) {
            uint64_t outIndex = offset + i;
            xLocal.SetValue(i, xGm.GetValue(GetInputIndex(outIndex, this->xStrides)));
            yLocal.SetValue(i, yGm.GetValue(GetInputIndex(outIndex, this->yStrides)));
        }
    } else {
        DataCopy(xLocal, xGm[offset], static_cast<uint32_t>(this->processDataNum));
        DataCopy(yLocal, yGm[offset], static_cast<uint32_t>(this->processDataNum));
    }
    xQueue.EnQue(xLocal);
    yQueue.EnQue(yLocal);
}

template<typename T>
__aicore__ inline void ReLUGrad<T>::Compute(int32_t progress)
{
    this->processDataNum = (progress == static_cast<int32_t>(this->tileNum) - 1) ?
                           this->tailDataNum : this->ubPartDataNum;
    LocalTensor<T> xLocal = xQueue.DeQue<T>();
    LocalTensor<T> yLocal = yQueue.DeQue<T>();
    LocalTensor<T> zLocal = zQueue.AllocTensor<T>();
    LocalTensor<uint8_t> sel = tmpBuf0.Get<uint8_t>();

    if constexpr (std::is_same_v<T, int32_t> || std::is_same_v<T, uint8_t> || std::is_same_v<T, int8_t>) {
        T zero = static_cast<T>(0);
        for (uint64_t i = 0; i < this->processDataNum; ++i) {
            T xValue = xLocal.GetValue(i);
            T yValue = yLocal.GetValue(i);
            zLocal.SetValue(i, (xValue > zero) ? yValue : zero);
        }
    } else {
        if (this->broadcastMode) {
            if constexpr (std::is_same_v<T, bfloat16_t>) {
                uint32_t n = static_cast<uint32_t>(this->processDataNum);
                LocalTensor<float> xf = bufXFloat.Get<float>();
                LocalTensor<float> yf = bufYFloat.Get<float>();
                LocalTensor<float> zf = bufZFloat.Get<float>();

                Cast(xf, xLocal, RoundMode::CAST_NONE, n);
                Cast(yf, yLocal, RoundMode::CAST_NONE, n);
                Compares(sel, xf, 0.0f, CMPMODE::GT, n);
                Select(zf, sel, yf, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, n);
                Cast(zLocal, zf, RoundMode::CAST_RINT, n);

                bufXFloat.FreeTensor(xf);
                bufYFloat.FreeTensor(yf);
                bufZFloat.FreeTensor(zf);
            } else {
                T zero = static_cast<T>(0);
                for (uint64_t i = 0; i < this->processDataNum; ++i) {
                    zLocal.SetValue(i, (static_cast<float>(xLocal.GetValue(i)) > 0.0f) ? yLocal.GetValue(i) : zero);
                }
            }
            zQueue.EnQue<T>(zLocal);
            xQueue.FreeTensor(xLocal);
            yQueue.FreeTensor(yLocal);
            return;
        }

        if constexpr (std::is_same_v<T, half>) {
            T zero = 0;
            uint64_t mask = processDataNum >= 128 ? 128 : processDataNum;
            int32_t repeat = static_cast<int32_t>((processDataNum + mask - 1) / mask);
            Compares(sel, xLocal, zero, CMPMODE::GT, mask, repeat, UnaryRepeatParams{1, 1, 8, 8});
            Select(zLocal, sel, yLocal, zero, SELMODE::VSEL_TENSOR_SCALAR_MODE, mask, repeat, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        } else if constexpr (std::is_same_v<T, bfloat16_t>) {
            uint32_t n = static_cast<uint32_t>(this->processDataNum);
            LocalTensor<float> xf = bufXFloat.Get<float>();
            LocalTensor<float> yf = bufYFloat.Get<float>();
            LocalTensor<float> zf = bufZFloat.Get<float>();

            Cast(xf, xLocal, RoundMode::CAST_NONE, n);
            Cast(yf, yLocal, RoundMode::CAST_NONE, n);
            Compares(sel, xf, 0.0f, CMPMODE::GT, n);
            Select(zf, sel, yf, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, n);
            Cast(zLocal, zf, RoundMode::CAST_RINT, n);

            bufXFloat.FreeTensor(xf);
            bufYFloat.FreeTensor(yf);
            bufZFloat.FreeTensor(zf);
        } else {
            T zero = 0;
            uint64_t mask = processDataNum >= 64 ? 64 : processDataNum;
            int32_t repeat = static_cast<int32_t>((processDataNum + mask - 1) / mask);
            Compares(sel, xLocal, zero, CMPMODE::GT, mask, repeat, UnaryRepeatParams{1, 1, 8, 8});
            Select(zLocal, sel, yLocal, zero, SELMODE::VSEL_TENSOR_SCALAR_MODE, mask, repeat, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        }
    }

    zQueue.EnQue<T>(zLocal);
    xQueue.FreeTensor(xLocal);
    yQueue.FreeTensor(yLocal);
}

template<typename T>
__aicore__ inline void ReLUGrad<T>::CopyOut(int32_t progress)
{
    this->processDataNum = (progress == static_cast<int32_t>(this->tileNum) - 1) ?
                           this->tailDataNum : this->ubPartDataNum;
    uint64_t offset = this->globalOffset + static_cast<uint64_t>(progress) * this->ubPartDataNum;
    LocalTensor<T> zLocal = zQueue.DeQue<T>();
    if (this->broadcastMode) {
        event_t eventIdSToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
        SetFlag<HardEvent::S_MTE3>(eventIdSToMTE3);
        WaitFlag<HardEvent::S_MTE3>(eventIdSToMTE3);
    }
    DataCopy(zGm[offset], zLocal, static_cast<uint32_t>(this->processDataNum));
    zQueue.FreeTensor(zLocal);
}

} // namespace NsReLUGrad

template <uint32_t schMode>
__global__ __aicore__ void re_lu_grad(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                       GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ReLUGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(ReLUGradTilingData, tilingData, tiling);

    NsReLUGrad::ReLUGrad<DTYPE_X> op;
    op.Init(x, y, z, &tilingData);
    op.Process();
}
#endif // RE_LU_GRAD_H
