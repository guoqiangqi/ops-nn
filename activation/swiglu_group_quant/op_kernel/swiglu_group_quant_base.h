/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file swiglu_group_quant_base.hpp
 * \brief Common base utilities for SwiGLU Group Dynamic Quant operator
 */
#ifndef SWIGLU_GROUP_QUANT_BASE_H
#define SWIGLU_GROUP_QUANT_BASE_H

#include "kernel_operator.h"

namespace SwigluGroupQuantOps {
using namespace AscendC;

// Constants
constexpr static uint32_t BLOCK_SIZE = 32;
constexpr static uint32_t FP32_BLOCK_NUM = 8;       // 32 / sizeof(float) = 8
constexpr static uint32_t FP16_BLOCK_NUM = 16;      // 32 / sizeof(half) = 16
constexpr static uint32_t BF16_BLOCK_NUM = 16;      // 32 / sizeof(bfloat16_t) = 16
constexpr static uint32_t HIF8_BLOCK_NUM = 32;      // 32 / sizeof(uint8_t) = 32
constexpr static uint32_t FP32_VECTOR_CAPACITY = 64; // one vector cycle processes 64 fp32 elements
constexpr static uint32_t DB_BUFFER = 2;
constexpr static uint32_t SINGLE_BUFFER = 1;
constexpr static uint32_t SWI_FACTOR = 2;           // x is 2H, output is H
constexpr static uint32_t DTYPE_FACTOR = 2;         // sizeof(float) / sizeof(bfloat16_t)

// Round mode constants
constexpr static uint32_t ROUND_MODE_HYBRID = 1;
constexpr static uint32_t ROUND_MODE_ROUND = 0;

class SwigluGroupQuantBase {
public:
    __aicore__ inline SwigluGroupQuantBase(){};

    __aicore__ inline void ParseTilingData(const SwigluGroupQuantTilingData& tilingData);

    // SiLU computation: silu(x) = x / (1 + exp(-x))
    __aicore__ inline void ComputeSilu(
        LocalTensor<float>& siluOut, LocalTensor<float>& x0,
        LocalTensor<float>& tmpBuf, uint32_t calCount);

    // ReduceMax: compute max value of a float32 tensor
    __aicore__ inline void ComputeReduceMax(
        const LocalTensor<float>& src, int32_t calCount, float& maxValue);

    // Align number to 32-byte boundary (in bytes)
    __aicore__ inline uint32_t AlignBytes(uint32_t number);

    // Align element count to block alignment
    __aicore__ inline uint32_t AlignToBlock(uint32_t elementCount, uint32_t elementSize);

    __aicore__ inline uint32_t CeilDiv(uint32_t x, uint32_t y);

    // Variable area
    uint32_t totalTokens_ = 0;
    uint32_t dim2H_ = 0;
    uint32_t dimH_ = 0;
    uint32_t isGroup_ = 0;
    uint32_t hasWeight_ = 0;
    uint32_t hasClamp_ = 0;
    float clampLimit_ = 0.0f;
    float dstTypeMaxFinite_ = 0.0f;
    uint32_t roundMode_ = ROUND_MODE_HYBRID;
    uint32_t groupNum_ = 0;
    uint32_t tileH_ = 0;
    uint32_t tileTokens_ = 0;
    uint32_t totalTiles_ = 0;
    uint32_t usedCoreNum_ = 0;
    uint32_t coreNumAll_ = 0;
    uint32_t ubSize_ = 0;
    uint32_t ubMaxH_ = 0;
    uint32_t blockIdx_ = 0;
    uint32_t tokensPerCore_ = 0;
    const SwigluGroupQuantTilingData* tilingData_ = nullptr;
};

__aicore__ inline void SwigluGroupQuantBase::ParseTilingData(
    const SwigluGroupQuantTilingData& tilingData)
{
    tilingData_ = &tilingData;
    coreNumAll_ = tilingData.coreNumAll;
    ubSize_ = tilingData.ubSize;
    totalTokens_ = tilingData.totalTokens;
    dim2H_ = tilingData.dim2H;
    dimH_ = tilingData.dimH;
    isGroup_ = tilingData.isGroup;
    hasWeight_ = tilingData.hasWeight;
    hasClamp_ = tilingData.hasClamp;
    clampLimit_ = tilingData.clampLimit;
    dstTypeMaxFinite_ = tilingData.dstTypeMaxFinite;
    roundMode_ = tilingData.roundMode;
    groupNum_ = tilingData.groupNum;
    tileH_ = tilingData.tileH;
    tileTokens_ = tilingData.tileTokens;
    totalTiles_ = tilingData.totalTiles;
    usedCoreNum_ = tilingData.usedCoreNum;
    tokensPerCore_ = tilingData.tokensPerCore;
    blockIdx_ = GetBlockIdx();
}

__aicore__ inline void SwigluGroupQuantBase::ComputeSilu(
    LocalTensor<float>& siluOut, LocalTensor<float>& x0,
    LocalTensor<float>& tmpBuf, uint32_t calCount)
{
    // silu(x0) = x0 / (1 + exp(-x0))
    // Step 1: tmp = -x0
    Muls(tmpBuf, x0, -1.0f, calCount);
    PipeBarrier<PIPE_V>();
    // Step 2: tmp = exp(-x0)
    Exp(tmpBuf, tmpBuf, calCount);
    PipeBarrier<PIPE_V>();
    // Step 3: tmp = 1 + exp(-x0)
    Adds(tmpBuf, tmpBuf, 1.0f, calCount);
    PipeBarrier<PIPE_V>();
    // Step 4: siluOut = x0 / (1 + exp(-x0))
    Div(siluOut, x0, tmpBuf, calCount);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void SwigluGroupQuantBase::ComputeReduceMax(
    const LocalTensor<float>& src, int32_t calCount, float& maxValue)
{
    // Reference: gelu_quant_base.h ComputeReduceMax
    uint32_t vectorCycles = calCount / FP32_VECTOR_CAPACITY;
    uint32_t remainElements = calCount % FP32_VECTOR_CAPACITY;

    BinaryRepeatParams repeatParams;
    repeatParams.dstBlkStride = 1;
    repeatParams.src0BlkStride = 1;
    repeatParams.src1BlkStride = 1;
    repeatParams.dstRepStride = 0;
    repeatParams.src0RepStride = FP32_BLOCK_NUM;
    repeatParams.src1RepStride = 0;

    // Step 1: fold remaining elements into the main block if both exist
    if (vectorCycles > 0 && remainElements > 0) {
        Max(src, src, src[vectorCycles * FP32_VECTOR_CAPACITY], remainElements, 1, repeatParams);
        PipeBarrier<PIPE_V>();
    }

    // Step 2: fold vector cycles pairwise
    if (vectorCycles > 1) {
        Max(src, src[FP32_VECTOR_CAPACITY], src, FP32_VECTOR_CAPACITY, vectorCycles - 1, repeatParams);
        PipeBarrier<PIPE_V>();
    }

    // Step 3: final WholeReduceMax
    WholeReduceMax(
        src, src, (vectorCycles == 0) ? remainElements : FP32_VECTOR_CAPACITY, 1, 1, 1,
        FP32_BLOCK_NUM, ReduceOrder::ORDER_ONLY_VALUE);

    // Step 4: V->S sync to read scalar
    event_t curEventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(curEventID);
    WaitFlag<HardEvent::V_S>(curEventID);

    maxValue = static_cast<float>(src.GetValue(0));
}

__aicore__ inline uint32_t SwigluGroupQuantBase::AlignBytes(uint32_t number)
{
    return (number + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE;
}

__aicore__ inline uint32_t SwigluGroupQuantBase::AlignToBlock(uint32_t elementCount, uint32_t elementSize)
{
    uint32_t bytes = elementCount * elementSize;
    return AlignBytes(bytes) / elementSize;
}

__aicore__ inline uint32_t SwigluGroupQuantBase::CeilDiv(uint32_t x, uint32_t y)
{
    return y == 0 ? 0 : (x + y - 1) / y;
}

} // namespace SwigluGroupQuantOps
#endif // SWIGLU_GROUP_QUANT_BASE_H