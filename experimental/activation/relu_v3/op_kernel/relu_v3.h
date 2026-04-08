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
 * \file relu_v3.h
 * \brief
 */
#ifndef __RELU_V3_H__
#define __RELU_V3_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "relu_v3_tiling_data.h"
#include "relu_v3_tiling_key.h"

namespace NsReluV3 {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t MASK_DMA_MIN_BYTES = 32U;

template <typename T>
class ReluV3 {
public:
    __aicore__ inline ReluV3(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR mask, const ReluV3TilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueMask;
    TBuf<QuePosition::VECCALC> tmpBuf0;
    TBuf<QuePosition::VECCALC> tmpBuf1;
    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;
    GlobalTensor<uint8_t> outputGMMask;

    uint32_t coreDataNum = 0;
    uint32_t tileNum = 0;
    uint32_t tileDataNum = 0;
    uint32_t tileMaskByteNum = 0;
    uint32_t tailDataNum = 0;
    uint32_t tailMaskByteNum = 0;
    uint32_t processDataNum = 0;
    uint32_t processMaskByteNum = 0;
    uint32_t tmpBufMode = 0; // 0:none, 1:float tmp only(bf16), 2:float+half tmp(int8/uint8)
};

template <typename T>
__aicore__ inline void ReluV3<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR mask, const ReluV3TilingData* tilingData)
{
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
    uint32_t coreIdx = AscendC::GetBlockIdx();
    uint32_t blockLen = static_cast<uint32_t>(tilingData->blockLen);

    uint32_t coreLoop = static_cast<uint32_t>(tilingData->loopCount);
    if (coreIdx < static_cast<uint32_t>(tilingData->bigCoreCount)) {
        coreLoop += 1U;
    }

    uint32_t startBlock =
        static_cast<uint32_t>(tilingData->loopCount) * coreIdx +
        (coreIdx < static_cast<uint32_t>(tilingData->bigCoreCount) ? coreIdx : static_cast<uint32_t>(tilingData->bigCoreCount));
    uint64_t startOffset = static_cast<uint64_t>(startBlock) * static_cast<uint64_t>(blockLen);
    uint64_t remain = static_cast<uint64_t>(tilingData->totalLength) - startOffset;
    uint64_t planned = static_cast<uint64_t>(coreLoop) * static_cast<uint64_t>(blockLen);
    uint64_t coreLen = planned < remain ? planned : remain;

    this->tileDataNum = blockLen;
    this->tmpBufMode = static_cast<uint32_t>(tilingData->tmpBufMode);
    // uint1(bit-packed) mask: 8 elements share 1 byte.
    this->tileMaskByteNum = this->tileDataNum >> 3; // blockLen is 256-aligned, divisible by 8
    this->tileNum = coreLoop;
    this->coreDataNum = static_cast<uint32_t>(coreLen);
    if (this->tileNum == 0U) {
        this->tailDataNum = 0U;
        this->tailMaskByteNum = 0U;
    } else {
        this->tailDataNum = this->coreDataNum - (this->tileNum - 1U) * this->tileDataNum;
        this->tailMaskByteNum = (this->tailDataNum + 7U) >> 3;
    }

    inputGMX.SetGlobalBuffer((__gm__ T*)x + startOffset, this->coreDataNum);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + startOffset, this->coreDataNum);
    outputGMMask.SetGlobalBuffer((__gm__ uint8_t*)mask + (startOffset >> 3), (this->coreDataNum + 7U) >> 3);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, this->tileDataNum * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, this->tileDataNum * sizeof(T));
    pipe.InitBuffer(outputQueueMask, BUFFER_NUM, this->tileMaskByteNum * sizeof(uint8_t));
    if (this->tmpBufMode >= 1U) {
        pipe.InitBuffer(tmpBuf0, this->tileDataNum * sizeof(float));
        if (this->tmpBufMode == 2U) {
            pipe.InitBuffer(tmpBuf1, this->tileDataNum * sizeof(half));
        }
    }
}

template <typename T>
__aicore__ inline void ReluV3<T>::CopyIn(int32_t progress)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    AscendC::DataCopy(xLocal, inputGMX[progress * this->tileDataNum], this->processDataNum);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void ReluV3<T>::CopyOut(int32_t progress)
{
    AscendC::LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    AscendC::DataCopy(outputGMY[progress * this->tileDataNum], yLocal, this->processDataNum);
    outputQueueY.FreeTensor(yLocal);

    AscendC::LocalTensor<uint8_t> maskLocal = outputQueueMask.DeQue<uint8_t>();
    uint32_t maskCopyBytes = this->processMaskByteNum < MASK_DMA_MIN_BYTES
                                 ? MASK_DMA_MIN_BYTES : this->processMaskByteNum;
    AscendC::DataCopy(outputGMMask[progress * this->tileMaskByteNum], maskLocal, maskCopyBytes);
    outputQueueMask.FreeTensor(maskLocal);
}

template <typename T>
__aicore__ inline void ReluV3<T>::Compute(int32_t progress)
{
    (void)progress;
    AscendC::LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    AscendC::LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    AscendC::LocalTensor<uint8_t> maskLocal = outputQueueMask.AllocTensor<uint8_t>();

    if constexpr (AscendC::Std::is_same<T, bfloat16_t>::value) {
        ASSERT(this->tmpBufMode >= 1U && "bf16 path requires float tmp buffer");
        AscendC::LocalTensor<float> tmp0 = tmpBuf0.Get<float>();
        AscendC::Cast(tmp0, xLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        PipeBarrier<PIPE_V>();
        AscendC::CompareScalar(maskLocal, tmp0, static_cast<float>(0), AscendC::CMPMODE::GT, this->processDataNum);
        PipeBarrier<PIPE_V>();
        AscendC::Maxs(tmp0, tmp0, static_cast<float>(0), this->processDataNum);
        PipeBarrier<PIPE_V>();
        AscendC::Cast(yLocal, tmp0, AscendC::RoundMode::CAST_ROUND, this->processDataNum);
    } else if constexpr (AscendC::Std::is_same<T, int8_t>::value || AscendC::Std::is_same<T, uint8_t>::value) {
        ASSERT(this->tmpBufMode == 2U && "int8/uint8 path requires float+half tmp buffers");
        AscendC::LocalTensor<float> tmp0 = tmpBuf0.Get<float>();
        AscendC::LocalTensor<half> tmp1 = tmpBuf1.Get<half>();
        AscendC::Cast(tmp1, xLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        PipeBarrier<PIPE_V>();
        AscendC::CompareScalar(maskLocal, tmp1, static_cast<half>(0), AscendC::CMPMODE::GT, this->processDataNum);
        PipeBarrier<PIPE_V>();
        AscendC::Cast(tmp0, tmp1, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        PipeBarrier<PIPE_V>();
        AscendC::Maxs(tmp0, tmp0, static_cast<float>(0), this->processDataNum);
        PipeBarrier<PIPE_V>();
        AscendC::Cast(tmp1, tmp0, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        PipeBarrier<PIPE_V>();
        AscendC::Cast(yLocal, tmp1, AscendC::RoundMode::CAST_RINT, this->processDataNum);
    } else if constexpr (AscendC::Std::is_same<T, int32_t>::value) {
        ASSERT(this->tmpBufMode >= 1U && "int32 path requires float tmp buffer for CompareScalar");
        AscendC::LocalTensor<float> tmp0 = tmpBuf0.Get<float>();
        AscendC::Cast(tmp0, xLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        PipeBarrier<PIPE_V>();
        AscendC::CompareScalar(maskLocal, tmp0, static_cast<float>(0), AscendC::CMPMODE::GT, this->processDataNum);
        AscendC::Maxs(yLocal, xLocal, static_cast<int32_t>(0), this->processDataNum);
    } else {
        AscendC::Maxs(yLocal, xLocal, static_cast<T>(0), this->processDataNum);
        AscendC::CompareScalar(maskLocal, xLocal, static_cast<T>(0), AscendC::CMPMODE::GT, this->processDataNum);
    }

    uint32_t tailBits = this->processDataNum & 7U;
    if (tailBits != 0U) {
        PipeBarrier<PIPE_V>();
        uint32_t lastByteIdx = this->processDataNum >> 3;
        uint8_t keepMask = static_cast<uint8_t>((1U << tailBits) - 1U);
        maskLocal.SetValue(lastByteIdx, static_cast<uint8_t>(maskLocal.GetValue(lastByteIdx) & keepMask));
    }

    outputQueueY.EnQue<T>(yLocal);
    outputQueueMask.EnQue<uint8_t>(maskLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void ReluV3<T>::Process()
{
    this->processDataNum = this->tileDataNum;
    this->processMaskByteNum = this->tileMaskByteNum;
    for (uint32_t i = 0; i < this->tileNum; i++) {
        if (i == this->tileNum - 1U) {
            this->processDataNum = this->tailDataNum;
            this->processMaskByteNum = this->tailMaskByteNum;
        }
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}

} // namespace NsReluV3
#endif // RELU_V3_H