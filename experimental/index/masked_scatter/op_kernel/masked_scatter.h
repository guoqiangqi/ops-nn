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
 * \file masked_scatter.h
 * \brief kernel implementation of masked_scatter, translated from TBE TIK version
 */

#ifndef __MASKED_SCATTER_H__
#define __MASKED_SCATTER_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "masked_scatter_tiling_data.h"
#include "masked_scatter_tiling_key.h"

namespace NsMaskedScatter {

using namespace AscendC;

constexpr int64_t BYTES_PER_BLOCK = 32;
constexpr int64_t MAX_VEC_PROCESS_NUM = 64;
constexpr int64_t TASK_ALIGN = 4096;
constexpr int64_t COUNT_TASK_ALIGN = TASK_ALIGN * 2;
constexpr int64_t COUNT_REDUCE_LEN = COUNT_TASK_ALIGN * 8;
constexpr uint32_t GATHER_MASK_SRC0_REPEAT_STRIDE = 8;

constexpr int64_t DTYPE_BYTES_FLOAT16 = 2;
constexpr int64_t DTYPE_BYTES_FLOAT32 = 4;
constexpr int64_t DTYPE_BYTES_INT32 = 4;
constexpr int64_t DTYPE_BYTES_INT16 = 2;
constexpr int64_t DTYPE_BYTES_INT8 = 1;
constexpr int64_t DTYPE_BYTES_UINT8 = 1;
constexpr int64_t DTYPE_BYTES_BOOL = 1;
constexpr int64_t DTYPE_BYTES_BF16 = 2;

template <typename T, typename U>
struct IsSameType {
    static constexpr bool value = false;
};

template <typename T>
struct IsSameType<T, T> {
    static constexpr bool value = true;
};

template <typename DTYPE>
class MaskedScatter {
public:
    __aicore__ inline MaskedScatter() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR mask, GM_ADDR updates, GM_ADDR y,
        const MaskedScatterTilingData* t);
    __aicore__ inline void Process();

private:
    __aicore__ inline int64_t CeilDiv(int64_t a, int64_t b);
    __aicore__ inline int64_t AlignDiv(int64_t a, int64_t b);
    __aicore__ inline int64_t GetTaskBlockSize();
    __aicore__ inline int64_t GetCountTaskAlign();
    __aicore__ inline int64_t GetCountReduceLen();
    __aicore__ inline int64_t CalcUpdatesStart(int64_t numElemMask);
    __aicore__ inline int64_t CountMaskNonZero(AscendC::LocalTensor<uint8_t>& maskUb, int64_t dataLen,
        int64_t countTaskAlign);
    __aicore__ inline int64_t Compute(int64_t inputOffset, int64_t updatesStart);
    __aicore__ inline int64_t GetDtypeBytesSize();

    AscendC::GlobalTensor<DTYPE> xGm_;
    AscendC::GlobalTensor<int8_t> maskGm_;
    AscendC::GlobalTensor<uint8_t> maskGmUint8_;
    AscendC::GlobalTensor<DTYPE> updatesGm_;
    AscendC::GlobalTensor<DTYPE> yGm_;

    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQueueX_;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQueueMask_;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQueueUpdates_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQueueY_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> yBuf_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> updatesBuf_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> boolBuf_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> fp16Buf_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> fp32Buf_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> sumBuf_;

    int64_t numElemX_;
    int64_t numElemMask_;
    int64_t numElemUpdates_;
    int64_t tilingCoreNum_;
    int64_t alignedElemPerCore_;
    int64_t dtypeBytesSize_;
    int64_t numElemPerBlock_;
    int64_t logiTaskNum_;
    int64_t logiTaskNumPerAicore_;
    int64_t logiTaskTail_;
};

template <typename DTYPE>
__aicore__ inline int64_t MaskedScatter<DTYPE>::GetDtypeBytesSize()
{
    return sizeof(DTYPE);
}

template <typename DTYPE>
__aicore__ inline int64_t MaskedScatter<DTYPE>::CeilDiv(int64_t a, int64_t b)
{
    return ((a + b - 1) / b);
}

template <typename DTYPE>
__aicore__ inline int64_t MaskedScatter<DTYPE>::AlignDiv(int64_t a, int64_t b)
{
    if (b != 0) {
        return ((a + b - 1) / b) * b;
    }
    return 0;
}

template <typename DTYPE>
__aicore__ inline int64_t MaskedScatter<DTYPE>::GetTaskBlockSize()
{
    int64_t blockSizeAligned = MAX_VEC_PROCESS_NUM;
    if (tilingCoreNum_ != 0) {
        int64_t blockSize = numElemX_ / tilingCoreNum_;
        blockSizeAligned = AlignDiv(blockSize, MAX_VEC_PROCESS_NUM);
    }
    if (numElemX_ >= tilingCoreNum_ * TASK_ALIGN) {
        blockSizeAligned = TASK_ALIGN;
    }
    if (numElemX_ <= MAX_VEC_PROCESS_NUM) {
        blockSizeAligned = MAX_VEC_PROCESS_NUM;
    }
    return blockSizeAligned;
}

template <typename DTYPE>
__aicore__ inline void MaskedScatter<DTYPE>::Init(GM_ADDR x, GM_ADDR mask, GM_ADDR updates, GM_ADDR y,
    const MaskedScatterTilingData* t)
{
    xGm_.SetGlobalBuffer((__gm__ DTYPE*)x);
    maskGm_.SetGlobalBuffer((__gm__ int8_t*)mask);
    maskGmUint8_.SetGlobalBuffer((__gm__ uint8_t*)mask);
    updatesGm_.SetGlobalBuffer((__gm__ DTYPE*)updates);
    yGm_.SetGlobalBuffer((__gm__ DTYPE*)y);

    numElemX_ = t->numElemX;
    numElemMask_ = t->numElemMask;
    numElemUpdates_ = t->numElemUpdates;
    tilingCoreNum_ = t->tilingCoreNum;

    dtypeBytesSize_ = GetDtypeBytesSize();
    numElemPerBlock_ = BYTES_PER_BLOCK / dtypeBytesSize_;

    alignedElemPerCore_ = GetTaskBlockSize();
    logiTaskNum_ = CeilDiv(numElemX_, alignedElemPerCore_);
    logiTaskNumPerAicore_ = logiTaskNum_ / tilingCoreNum_;
    logiTaskTail_ = logiTaskNum_ % tilingCoreNum_;

    pipe_.InitBuffer(yBuf_, TASK_ALIGN * dtypeBytesSize_);
    pipe_.InitBuffer(updatesBuf_, TASK_ALIGN * dtypeBytesSize_);
    pipe_.InitBuffer(boolBuf_, COUNT_REDUCE_LEN * DTYPE_BYTES_BOOL);
    pipe_.InitBuffer(fp16Buf_, COUNT_TASK_ALIGN * DTYPE_BYTES_FLOAT16);
    pipe_.InitBuffer(fp32Buf_, COUNT_TASK_ALIGN * DTYPE_BYTES_FLOAT32);
    pipe_.InitBuffer(sumBuf_, COUNT_TASK_ALIGN * DTYPE_BYTES_FLOAT32);
}

template <typename DTYPE>
__aicore__ inline int64_t MaskedScatter<DTYPE>::CountMaskNonZero(
    AscendC::LocalTensor<uint8_t>& maskUb, int64_t dataLen, int64_t countTaskAlign)
{
    int64_t sumCount = 0;
    int64_t chunkOffset = 0;
    while (chunkOffset < dataLen) {
        int64_t chunkLen = countTaskAlign;
        if (chunkOffset + chunkLen > dataLen) {
            chunkLen = dataLen - chunkOffset;
        }

        int64_t reduceAlignedLen = AlignDiv(chunkLen, MAX_VEC_PROCESS_NUM);
        if (reduceAlignedLen > chunkLen) {
            for (int64_t i = chunkLen; i < reduceAlignedLen; i++) {
                maskUb.SetValue(chunkOffset + i, 0);
            }
        }

        AscendC::LocalTensor<half> fp16Ub = fp16Buf_.Get<half>();
        AscendC::Cast(fp16Ub, maskUb[chunkOffset], RoundMode::CAST_NONE, static_cast<uint32_t>(reduceAlignedLen));
        PipeBarrier<PIPE_V>();

        AscendC::LocalTensor<float> fp32Ub = fp32Buf_.Get<float>();
        AscendC::Cast(fp32Ub, fp16Ub, RoundMode::CAST_NONE, static_cast<uint32_t>(reduceAlignedLen));
        PipeBarrier<PIPE_V>();

        AscendC::LocalTensor<float> sumUb = sumBuf_.Get<float>();
        int64_t repeatTimes = CeilDiv(reduceAlignedLen, MAX_VEC_PROCESS_NUM);
        AscendC::WholeReduceSum<float>(sumUb, fp32Ub, MAX_VEC_PROCESS_NUM, static_cast<int32_t>(repeatTimes), 1, 1,
            AscendC::DEFAULT_REPEAT_STRIDE);
        PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum<float>(sumUb, sumUb, static_cast<int32_t>(repeatTimes), 1, 1, 1,
            AscendC::DEFAULT_REPEAT_STRIDE);
        PipeBarrier<PIPE_V>();
        event_t eventVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eventVS);
        WaitFlag<HardEvent::V_S>(eventVS);

        float sumResFp32 = sumUb.GetValue(0);
        sumCount += static_cast<int64_t>(static_cast<int32_t>(sumResFp32 + 0.5f));
        chunkOffset += chunkLen;
    }

    return sumCount;
}

template <typename DTYPE>
__aicore__ inline int64_t MaskedScatter<DTYPE>::GetCountTaskAlign()
{
    if constexpr (IsSameType<DTYPE, int32_t>::value) {
        if (numElemX_ > 100000) {
            return COUNT_TASK_ALIGN;
        }
    }
    if constexpr (IsSameType<DTYPE, uint8_t>::value) {
        if (numElemX_ > 20000 && numElemX_ <= 100000) {
            return COUNT_TASK_ALIGN;
        }
    }
    if constexpr (IsSameType<DTYPE, int16_t>::value) {
        if (numElemX_ > 100000) {
            return COUNT_TASK_ALIGN;
        }
    }
    if constexpr (IsSameType<DTYPE, int8_t>::value) {
        if (numElemX_ > 100000 && numElemX_ <= 500000) {
            return COUNT_TASK_ALIGN;
        }
    }
    if constexpr (IsSameType<DTYPE, float>::value) {
        if (numElemX_ > 80000 && numElemX_ <= 200000) {
            return COUNT_TASK_ALIGN;
        }
    }
    if (dtypeBytesSize_ == DTYPE_BYTES_FLOAT16 && numElemX_ > 20000 && numElemX_ <= 100000) {
        return COUNT_TASK_ALIGN;
    }
    return TASK_ALIGN;
}

template <typename DTYPE>
__aicore__ inline int64_t MaskedScatter<DTYPE>::GetCountReduceLen()
{
    if (GetCountTaskAlign() == TASK_ALIGN) {
        return TASK_ALIGN * 2;
    }
    return COUNT_REDUCE_LEN;
}

template <typename DTYPE>
__aicore__ inline int64_t MaskedScatter<DTYPE>::CalcUpdatesStart(int64_t numElemMask)
{
    int64_t sumCount = 0;

    int64_t dataMoveLength = GetCountReduceLen();
    if (numElemMask < dataMoveLength && numElemMask > 0) {
        dataMoveLength = numElemMask;
    }
    int64_t iters = CeilDiv(numElemMask, dataMoveLength);

    int64_t burst = CeilDiv(dataMoveLength * DTYPE_BYTES_BOOL, BYTES_PER_BLOCK);
    int64_t remainLength = numElemMask - (iters - 1) * dataMoveLength;

    for (int64_t ubIdx = 0; ubIdx < iters; ubIdx++) {
        int64_t offset = CeilDiv(dataMoveLength * DTYPE_BYTES_BOOL, BYTES_PER_BLOCK) * BYTES_PER_BLOCK * ubIdx;
        int64_t curBurst = burst;
        int64_t curDataLen = dataMoveLength;

        if (ubIdx == iters - 1 && remainLength > 0) {
            curBurst = CeilDiv(remainLength * DTYPE_BYTES_BOOL, BYTES_PER_BLOCK);
            curDataLen = remainLength;
        }

        AscendC::LocalTensor<uint8_t> maskUb = boolBuf_.Get<uint8_t>();
        AscendC::DataCopyExtParams maskParams{1, static_cast<uint32_t>(curBurst * BYTES_PER_BLOCK), 0, 0, 0};
        AscendC::DataCopyPadExtParams<uint8_t> maskPadParams{true, 0, 0, 0};
        AscendC::DataCopyPad(maskUb, maskGmUint8_[offset], maskParams, maskPadParams);
        event_t eventMte2V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventMte2V);
        WaitFlag<HardEvent::MTE2_V>(eventMte2V);

        sumCount += CountMaskNonZero(maskUb, curDataLen, GetCountTaskAlign());
    }

    return sumCount;
}

template <typename DTYPE>
__aicore__ inline int64_t MaskedScatter<DTYPE>::Compute(int64_t inputOffset, int64_t updatesStart)
{
    int64_t numElemPerInput = alignedElemPerCore_;
    int64_t burstMask = alignedElemPerCore_ / BYTES_PER_BLOCK;

    if (inputOffset + alignedElemPerCore_ > numElemX_) {
        numElemPerInput = numElemX_ - inputOffset;
        burstMask = CeilDiv(numElemPerInput, BYTES_PER_BLOCK);
    }

    int64_t burstX = CeilDiv(numElemPerInput, numElemPerBlock_);

    int64_t numRemainUpdates = numElemUpdates_ - updatesStart;
    bool updatesEnoughForTile = (numRemainUpdates >= numElemPerInput);
    int64_t numElemUpdatesCopy = updatesEnoughForTile ? numElemPerInput : numRemainUpdates;
    int64_t burstUpdates = CeilDiv(numElemUpdatesCopy, numElemPerBlock_);

    AscendC::LocalTensor<DTYPE> yUb = yBuf_.Get<DTYPE>();
    AscendC::DataCopyExtParams xParams{1, static_cast<uint32_t>(burstX * numElemPerBlock_ * dtypeBytesSize_), 0, 0, 0};
    AscendC::DataCopyPadExtParams<DTYPE> xPadParams{true, 0, 0, 0};
    AscendC::DataCopyPad(yUb, xGm_[inputOffset], xParams, xPadParams);

    AscendC::LocalTensor<int8_t> maskUb = boolBuf_.Get<int8_t>();
    AscendC::DataCopyExtParams maskParams{1, static_cast<uint32_t>(burstMask * BYTES_PER_BLOCK), 0, 0, 0};
    AscendC::DataCopyPadExtParams<int8_t> maskPadParams{false, 0, 0, false};
    AscendC::DataCopyPad(maskUb, maskGm_[inputOffset], maskParams, maskPadParams);

    int64_t updatesOffsetUb = 0;
    if (numElemUpdatesCopy > 0) {
        AscendC::LocalTensor<DTYPE> updatesUb = updatesBuf_.Get<DTYPE>();

        uint32_t updatesBytes = static_cast<uint32_t>(AlignDiv(numElemUpdatesCopy * dtypeBytesSize_, BYTES_PER_BLOCK));
        AscendC::DataCopyExtParams updatesParams{1, updatesBytes, 0, 0, 0};
        AscendC::DataCopyPadExtParams<DTYPE> updatesPadParams{true, 0, 0, 0};

        if (updatesEnoughForTile) {
            AscendC::DataCopyPad(updatesUb, updatesGm_[updatesStart], updatesParams, updatesPadParams);
            event_t eventMte2S = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
            SetFlag<HardEvent::MTE2_S>(eventMte2S);
            WaitFlag<HardEvent::MTE2_S>(eventMte2S);

            for (int64_t offset = 0; offset < numElemPerInput; offset++) {
                if (maskUb.GetValue(offset) != 0) {
                    yUb.SetValue(offset, updatesUb.GetValue(updatesOffsetUb));
                    updatesOffsetUb++;
                }
            }
        } else {
            int64_t updatesBackOffset = 0;
            int64_t alignedNumElemUpdates = AlignDiv(numElemUpdates_, numElemPerBlock_);
            if (updatesStart + burstUpdates * numElemPerBlock_ > alignedNumElemUpdates) {
                updatesBackOffset = updatesStart + burstUpdates * numElemPerBlock_ - alignedNumElemUpdates;
            }

            AscendC::DataCopyPad(updatesUb, updatesGm_[updatesStart - updatesBackOffset], updatesParams,
                updatesPadParams);
            event_t eventMte2S = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
            SetFlag<HardEvent::MTE2_S>(eventMte2S);
            WaitFlag<HardEvent::MTE2_S>(eventMte2S);

            for (int64_t offset = 0; offset < numElemPerInput; offset++) {
                if (maskUb.GetValue(offset) != 0 && updatesOffsetUb < numElemUpdatesCopy) {
                    yUb.SetValue(offset, updatesUb.GetValue(updatesOffsetUb + updatesBackOffset));
                    updatesOffsetUb++;
                }
            }
        }
    } else {
        event_t eventMte2S = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(eventMte2S);
        WaitFlag<HardEvent::MTE2_S>(eventMte2S);
    }
    updatesStart += updatesOffsetUb;

    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::DataCopyExtParams yParams{1, static_cast<uint32_t>(burstX * numElemPerBlock_ * dtypeBytesSize_), 0, 0, 0};
    AscendC::DataCopyPad(yGm_[inputOffset], yUb, yParams);

    return updatesStart;
}

template <typename DTYPE>
__aicore__ inline void MaskedScatter<DTYPE>::Process()
{
    int64_t aicoreIdx = GetBlockIdx();

    int64_t coreTaskNum = logiTaskNumPerAicore_;
    if (aicoreIdx < logiTaskTail_) {
        coreTaskNum++;
    }

    int64_t preCoreTaskNum = (logiTaskNumPerAicore_ + 1) * aicoreIdx;
    if (aicoreIdx > logiTaskTail_) {
        preCoreTaskNum = (logiTaskNumPerAicore_ + 1) * logiTaskTail_ +
                         (aicoreIdx - logiTaskTail_) * logiTaskNumPerAicore_;
    }

    int64_t taskUpdatesStart = 0;
    if (coreTaskNum > 0) {
        taskUpdatesStart = CalcUpdatesStart(preCoreTaskNum * alignedElemPerCore_);
    }
    for (int64_t taskIdx = 0; taskIdx < coreTaskNum; taskIdx++) {
        taskUpdatesStart = Compute((preCoreTaskNum + taskIdx) * alignedElemPerCore_, taskUpdatesStart);
    }
}

} // namespace NsMaskedScatter

#endif // __MASKED_SCATTER_H__
