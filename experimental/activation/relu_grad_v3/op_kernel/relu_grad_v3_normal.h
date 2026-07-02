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

#ifndef RELU_GRAD_V3_NORMAL_H
#define RELU_GRAD_V3_NORMAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "relu_grad_v3_tiling_data.h"

namespace NsReluGradV3 {

using namespace AscendC;

constexpr int32_t RELU_GRAD_V3_BUFFER_NUM = 2;

template<typename T>
class ReluGradV3Normal {
public:
    __aicore__ inline ReluGradV3Normal() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const ReluGradV3TilingData* tilingData,
                                TPipe& pipeIn)
    {
        this->pipe = &pipeIn;
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        uint64_t coreIdx = AscendC::GetBlockIdx();
        this->totalLength = tilingData->totalLength;
        this->ubPartDataNum = tilingData->ubPartDataNum;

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

        xGm.SetGlobalBuffer((__gm__ T*)x, this->totalLength);
        yGm.SetGlobalBuffer((__gm__ T*)y, this->totalLength);
        zGm.SetGlobalBuffer((__gm__ T*)z, this->totalLength);

        pipe->InitBuffer(xQueue, RELU_GRAD_V3_BUFFER_NUM, this->ubPartDataNum * sizeof(T));
        pipe->InitBuffer(yQueue, RELU_GRAD_V3_BUFFER_NUM, this->ubPartDataNum * sizeof(T));
        pipe->InitBuffer(zQueue, RELU_GRAD_V3_BUFFER_NUM, this->ubPartDataNum * sizeof(T));
        if constexpr (std::is_same_v<T, half> || std::is_same_v<T, float>) {
            pipe->InitBuffer(tmpBuf0, this->ubPartDataNum * sizeof(uint8_t));
        } else if constexpr (std::is_same_v<T, bfloat16_t>) {
            pipe->InitBuffer(tmpBuf0, this->ubPartDataNum * sizeof(uint8_t));
            pipe->InitBuffer(bufXFloat, this->ubPartDataNum * sizeof(float));
            pipe->InitBuffer(bufYFloat, this->ubPartDataNum * sizeof(float));
            pipe->InitBuffer(bufZFloat, this->ubPartDataNum * sizeof(float));
        } else if constexpr (std::is_same_v<T, uint8_t> || std::is_same_v<T, int8_t>) {
            pipe->InitBuffer(bufXFloat, this->ubPartDataNum * sizeof(half));
            pipe->InitBuffer(bufYFloat, this->ubPartDataNum * sizeof(half));
        }
    }

    __aicore__ inline void Process()
    {
        int32_t loopCount = static_cast<int32_t>(this->tileNum);
        for (int32_t i = 0; i < loopCount; ++i) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        this->processDataNum = (progress == static_cast<int32_t>(this->tileNum) - 1) ?
                               this->tailDataNum : this->ubPartDataNum;
        uint64_t offset = this->globalOffset + static_cast<uint64_t>(progress) * this->ubPartDataNum;
        LocalTensor<T> xLocal = xQueue.AllocTensor<T>();
        LocalTensor<T> yLocal = yQueue.AllocTensor<T>();
        DataCopy(xLocal, xGm[offset], static_cast<uint32_t>(this->processDataNum));
        DataCopy(yLocal, yGm[offset], static_cast<uint32_t>(this->processDataNum));
        xQueue.EnQue(xLocal);
        yQueue.EnQue(yLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        this->processDataNum = (progress == static_cast<int32_t>(this->tileNum) - 1) ?
                               this->tailDataNum : this->ubPartDataNum;
        LocalTensor<T> xLocal = xQueue.DeQue<T>();
        LocalTensor<T> yLocal = yQueue.DeQue<T>();
        LocalTensor<T> zLocal = zQueue.AllocTensor<T>();

        if constexpr (std::is_same_v<T, int32_t>) {
            Duplicate(zLocal, static_cast<int32_t>(1), this->processDataNum);
            Min(zLocal, xLocal, zLocal, this->processDataNum);
            Duplicate(xLocal, static_cast<int32_t>(0), this->processDataNum);
            Max(zLocal, zLocal, xLocal, this->processDataNum);
            Mul(zLocal, yLocal, zLocal, this->processDataNum);
        } else if constexpr (std::is_same_v<T, uint8_t> || std::is_same_v<T, int8_t>) {
            LocalTensor<half> xHalf = bufXFloat.Get<half>();
            LocalTensor<half> yHalf = bufYFloat.Get<half>();
            Cast(xHalf, xLocal, RoundMode::CAST_NONE, this->processDataNum);
            Duplicate(yHalf, static_cast<half>(0.000000059604644775390625), this->processDataNum);
            Min(xHalf, xHalf, yHalf, this->processDataNum);
            Duplicate(yHalf, static_cast<half>(0.0), this->processDataNum);
            Max(yHalf, xHalf, yHalf, this->processDataNum);
            Duplicate(xHalf, static_cast<half>(4096), this->processDataNum);
            Mul(yHalf, xHalf, yHalf, this->processDataNum);
            Mul(yHalf, yHalf, xHalf, this->processDataNum);
            Cast(xHalf, yLocal, RoundMode::CAST_NONE, this->processDataNum);
            Mul(yHalf, yHalf, xHalf, this->processDataNum);
            Cast(zLocal, yHalf, RoundMode::CAST_RINT, this->processDataNum);
            bufXFloat.FreeTensor(xHalf);
            bufYFloat.FreeTensor(yHalf);
        } else if constexpr (std::is_same_v<T, half>) {
            LocalTensor<uint8_t> sel = tmpBuf0.Get<uint8_t>();
            T zero = 0;
            uint64_t mask = processDataNum >= 128 ? 128 : processDataNum;
            int32_t repeat = static_cast<int32_t>((processDataNum + mask - 1) / mask);
            Compares(sel, xLocal, zero, CMPMODE::GT, mask, repeat, UnaryRepeatParams{1, 1, 8, 8});
            Select(zLocal, sel, yLocal, zero, SELMODE::VSEL_TENSOR_SCALAR_MODE, mask, repeat,
                   BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        } else if constexpr (std::is_same_v<T, bfloat16_t>) {
            LocalTensor<uint8_t> sel = tmpBuf0.Get<uint8_t>();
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
            LocalTensor<uint8_t> sel = tmpBuf0.Get<uint8_t>();
            T zero = 0;
            uint64_t mask = processDataNum >= 64 ? 64 : processDataNum;
            int32_t repeat = static_cast<int32_t>((processDataNum + mask - 1) / mask);
            Compares(sel, xLocal, zero, CMPMODE::GT, mask, repeat, UnaryRepeatParams{1, 1, 8, 8});
            Select(zLocal, sel, yLocal, zero, SELMODE::VSEL_TENSOR_SCALAR_MODE, mask, repeat,
                   BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        }

        zQueue.EnQue<T>(zLocal);
        xQueue.FreeTensor(xLocal);
        yQueue.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        this->processDataNum = (progress == static_cast<int32_t>(this->tileNum) - 1) ?
                               this->tailDataNum : this->ubPartDataNum;
        uint64_t offset = this->globalOffset + static_cast<uint64_t>(progress) * this->ubPartDataNum;
        LocalTensor<T> zLocal = zQueue.DeQue<T>();
        DataCopy(zGm[offset], zLocal, static_cast<uint32_t>(this->processDataNum));
        zQueue.FreeTensor(zLocal);
    }

    TPipe* pipe;
    TQue<QuePosition::VECIN, RELU_GRAD_V3_BUFFER_NUM> xQueue;
    TQue<QuePosition::VECIN, RELU_GRAD_V3_BUFFER_NUM> yQueue;
    TQue<QuePosition::VECOUT, RELU_GRAD_V3_BUFFER_NUM> zQueue;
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
};

} // namespace NsReluGradV3

#endif // RELU_GRAD_V3_NORMAL_H
