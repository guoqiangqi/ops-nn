/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef EXPERIMENTAL_ACTIVATION_LOGSIGMOID_GRAD_H_
#define EXPERIMENTAL_ACTIVATION_LOGSIGMOID_GRAD_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "logsigmoid_grad_tiling_data.h"
#include "logsigmoid_grad_tiling_key.h"

namespace NsLogsigmoidGrad {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t DATA_COPY_ALIGN_BYTES = 32;
constexpr int64_t COMPARE_ALIGN_BYTES = 256;

__aicore__ inline int64_t AlignUp(int64_t value, int64_t align)
{
    if (align == 0) {
        return value;
    }
    return ((value + align - 1) / align) * align;
}

__aicore__ inline int64_t GetCompareLength(int64_t validLength)
{
    int64_t floatSize = static_cast<int64_t>(sizeof(float));
    if (floatSize == 0) {
        return validLength;
    }
    int64_t compareElements = COMPARE_ALIGN_BYTES / floatSize;
    if (compareElements == 0) {
        compareElements = 1;
    }
    return AlignUp(validLength, compareElements);
}

template <typename T>
struct LogSigmoidGradGmTensors {
    GlobalTensor<T> gradOutput;
    GlobalTensor<T> self;
    GlobalTensor<T> out;
};

template <typename T>
__aicore__ inline int64_t GetValidLength(int64_t blockLength, int64_t tileLength, int64_t tileIndex, int64_t tileNum)
{
    if (tileIndex == tileNum - 1) {
        return blockLength - (tileNum - 1) * tileLength;
    }
    return tileLength;
}

template <typename T>
__aicore__ inline int64_t GetTileNum(int64_t blockLength, int64_t tileLength)
{
    if (tileLength == 0) {
        return 0;
    }
    return (blockLength + tileLength - 1) / tileLength;
}

template <typename T>
__aicore__ inline void InitBlockTensors(GM_ADDR gradOutput, GM_ADDR self, GM_ADDR out,
                                        const LogsigmoidGradTilingData *tilingData,
                                        LogSigmoidGradGmTensors<T> &gmTensors, int64_t &blockLength,
                                        int64_t &tileLength)
{
    int64_t blockIdx = GetBlockIdx();
    if (blockIdx < tilingData->formerNum) {
        blockLength = tilingData->formerLength;
        int64_t offset = tilingData->formerLength * blockIdx;
        gmTensors.gradOutput.SetGlobalBuffer((__gm__ T *)gradOutput + offset, tilingData->formerLength);
        gmTensors.self.SetGlobalBuffer((__gm__ T *)self + offset, tilingData->formerLength);
        gmTensors.out.SetGlobalBuffer((__gm__ T *)out + offset, tilingData->formerLength);
    } else {
        blockLength = tilingData->tailLength;
        int64_t offset = tilingData->formerLength * tilingData->formerNum;
        gmTensors.gradOutput.SetGlobalBuffer((__gm__ T *)gradOutput + offset, tilingData->tailLength);
        gmTensors.self.SetGlobalBuffer((__gm__ T *)self + offset, tilingData->tailLength);
        gmTensors.out.SetGlobalBuffer((__gm__ T *)out + offset, tilingData->tailLength);
    }
    tileLength = tilingData->tileLength;
}

template <typename T>
__aicore__ inline void CopyInCommon(TQue<TPosition::VECIN, BUFFER_NUM> &gradQueue,
                                    TQue<TPosition::VECIN, BUFFER_NUM> &selfQueue,
                                    const LogSigmoidGradGmTensors<T> &gmTensors, int64_t progress,
                                    int64_t tileLength, int64_t validLength, int64_t alignedLength,
                                    int64_t compareLength)
{
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(validLength * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{true, 0, static_cast<uint8_t>(alignedLength - validLength), static_cast<T>(0)};
    LocalTensor<T> gradOutputLocal = gradQueue.AllocTensor<T>();
    LocalTensor<T> selfLocal = selfQueue.AllocTensor<T>();
    DataCopyPad(gradOutputLocal, gmTensors.gradOutput[progress * tileLength], copyParams, padParams);
    DataCopyPad(selfLocal, gmTensors.self[progress * tileLength], copyParams, padParams);
    if (compareLength > alignedLength) {
        uint32_t tailLength = static_cast<uint32_t>(compareLength - alignedLength);
        Duplicate(gradOutputLocal[alignedLength], static_cast<T>(0), tailLength);
        Duplicate(selfLocal[alignedLength], static_cast<T>(0), tailLength);
    }
    gradQueue.EnQue(gradOutputLocal);
    selfQueue.EnQue(selfLocal);
}

template <typename T>
__aicore__ inline void CopyOutCommon(TQue<TPosition::VECOUT, BUFFER_NUM> &outQueue,
                                     const LogSigmoidGradGmTensors<T> &gmTensors, int64_t progress,
                                     int64_t tileLength, int64_t validLength)
{
    LocalTensor<T> outLocal = outQueue.DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(validLength * sizeof(T)), 0, 0, 0};
    DataCopyPad(gmTensors.out[progress * tileLength], outLocal, copyParams);
    outQueue.FreeTensor(outLocal);
}

template <typename T>
__aicore__ inline void ReleaseInputCommon(TQue<TPosition::VECIN, BUFFER_NUM> &gradQueue,
                                          TQue<TPosition::VECIN, BUFFER_NUM> &selfQueue,
                                          LocalTensor<T> &gradOutputLocal, LocalTensor<T> &selfLocal)
{
    gradQueue.FreeTensor(gradOutputLocal);
    selfQueue.FreeTensor(selfLocal);
}

template <typename T>
__aicore__ inline void InitBaseQueues(TPipe *pipe, int64_t tileLength, TQue<TPosition::VECIN, BUFFER_NUM> &gradQueue,
                                      TQue<TPosition::VECIN, BUFFER_NUM> &selfQueue,
                                      TQue<TPosition::VECOUT, BUFFER_NUM> &outQueue)
{
    pipe->InitBuffer(gradQueue, BUFFER_NUM, tileLength * sizeof(T));
    pipe->InitBuffer(selfQueue, BUFFER_NUM, tileLength * sizeof(T));
    pipe->InitBuffer(outQueue, BUFFER_NUM, tileLength * sizeof(T));
}

template <typename T>
__aicore__ inline void InitFp32WorkBuffers(TPipe *pipe, int64_t tileLength, TBuf<TPosition::VECCALC> &tmp0Buf,
                                           TBuf<TPosition::VECCALC> &tmp1Buf, TBuf<TPosition::VECCALC> &tmp2Buf,
                                           TBuf<TPosition::VECCALC> &compareMaskBuf)
{
    pipe->InitBuffer(tmp0Buf, tileLength * sizeof(float));
    pipe->InitBuffer(tmp1Buf, tileLength * sizeof(float));
    pipe->InitBuffer(tmp2Buf, tileLength * sizeof(float));
    pipe->InitBuffer(compareMaskBuf, tileLength * sizeof(uint8_t));
}

template <typename T>
__aicore__ inline void InitCastWorkBuffers(TPipe *pipe, int64_t tileLength, TBuf<TPosition::VECCALC> &gradFp32Buf,
                                           TBuf<TPosition::VECCALC> &selfFp32Buf,
                                           TBuf<TPosition::VECCALC> &tmp0Buf, TBuf<TPosition::VECCALC> &tmp1Buf,
                                           TBuf<TPosition::VECCALC> &tmp2Buf,
                                           TBuf<TPosition::VECCALC> &compareMaskBuf)
{
    pipe->InitBuffer(gradFp32Buf, tileLength * sizeof(float));
    pipe->InitBuffer(selfFp32Buf, tileLength * sizeof(float));
    InitFp32WorkBuffers<T>(pipe, tileLength, tmp0Buf, tmp1Buf, tmp2Buf, compareMaskBuf);
}

template <typename Kernel, typename T>
__aicore__ inline void RunTiles(Kernel &kernel, int64_t blockLength, int64_t tileLength)
{
    int64_t tileNum = GetTileNum<T>(blockLength, tileLength);
    if (tileNum == 0) {
        return;
    }
    int64_t typeSize = static_cast<int64_t>(sizeof(T));
    if (typeSize == 0) {
        return;
    }
    int64_t alignNum = DATA_COPY_ALIGN_BYTES / typeSize;
    for (int64_t i = 0; i < tileNum; ++i) {
        int64_t validLength = GetValidLength<T>(blockLength, tileLength, i, tileNum);
        int64_t alignedLength = AlignUp(validLength, alignNum);
        kernel.ProcessTile(i, validLength, alignedLength);
    }
}

template <typename T>
__aicore__ inline void RunCoreMath(LocalTensor<float> gradTensor, LocalTensor<float> selfTensor,
                                   LocalTensor<float> resultTensor, LocalTensor<float> tmp0,
                                   LocalTensor<float> tmp1, LocalTensor<float> tmp2,
                                   LocalTensor<uint8_t> compareMask, int64_t compareLength)
{
    Abs(tmp0, selfTensor, static_cast<uint32_t>(compareLength));
    PipeBarrier<PIPE_V>();
    Muls(tmp0, tmp0, -1.0f, static_cast<uint32_t>(compareLength));
    Exp(tmp0, tmp0, static_cast<uint32_t>(compareLength));
    PipeBarrier<PIPE_V>();
    Duplicate(tmp1, 1.0f, static_cast<uint32_t>(compareLength));
    PipeBarrier<PIPE_V>();
    CompareScalar(compareMask, selfTensor, 0.0f, CMPMODE::LT, static_cast<uint32_t>(compareLength));
    PipeBarrier<PIPE_V>();
    Select<float, uint8_t>(tmp2, compareMask, tmp1, tmp0, SELMODE::VSEL_TENSOR_TENSOR_MODE,
                           static_cast<uint32_t>(compareLength));
    PipeBarrier<PIPE_V>();
    Adds(tmp1, tmp0, 1.0f, static_cast<uint32_t>(compareLength));
    PipeBarrier<PIPE_V>();
    Div(tmp2, tmp2, tmp1, static_cast<uint32_t>(compareLength));
    PipeBarrier<PIPE_V>();
    Mul(resultTensor, gradTensor, tmp2, static_cast<uint32_t>(compareLength));
}

template <typename T>
class KernelLogSigmoidGradFp32 {
public:
    __aicore__ inline void Init(GM_ADDR gradOutput, GM_ADDR self, GM_ADDR buffer, GM_ADDR out,
                                const LogsigmoidGradTilingData *tilingData, TPipe *pipe)
    {
        (void)buffer;
        pipe_ = pipe;
        InitBlockTensors(gradOutput, self, out, tilingData, gmTensors_, blockLength_, tileLength_);
        InitBaseQueues<T>(pipe_, tileLength_, gradQueue_, selfQueue_, outQueue_);
        InitFp32WorkBuffers<T>(pipe_, tileLength_, tmp0Buf_, tmp1Buf_, tmp2Buf_, compareMaskBuf_);
    }

    __aicore__ inline void Process()
    {
        RunTiles<KernelLogSigmoidGradFp32<T>, T>(*this, blockLength_, tileLength_);
    }

    __aicore__ inline void ProcessTile(int64_t progress, int64_t validLength, int64_t alignedLength)
    {
        int64_t compareLength = GetCompareLength(validLength);
        CopyInCommon(gradQueue_, selfQueue_, gmTensors_, progress, tileLength_, validLength, alignedLength,
                     compareLength);
        LocalTensor<T> gradOutputLocal = gradQueue_.DeQue<T>();
        LocalTensor<T> selfLocal = selfQueue_.DeQue<T>();
        LocalTensor<T> outLocal = outQueue_.AllocTensor<T>();
        LocalTensor<float> tmp0 = tmp0Buf_.Get<float>();
        LocalTensor<float> tmp1 = tmp1Buf_.Get<float>();
        LocalTensor<float> tmp2 = tmp2Buf_.Get<float>();
        LocalTensor<uint8_t> compareMask = compareMaskBuf_.Get<uint8_t>();
        RunCoreMath<T>(gradOutputLocal, selfLocal, outLocal, tmp0, tmp1, tmp2, compareMask, compareLength);
        outQueue_.EnQue<T>(outLocal);
        ReleaseInputCommon(gradQueue_, selfQueue_, gradOutputLocal, selfLocal);
        CopyOutCommon(outQueue_, gmTensors_, progress, tileLength_, validLength);
    }

private:
    // Cast path keeps extra fp32 staging buffers.
    TPipe *pipe_ = nullptr;
    TQue<TPosition::VECIN, BUFFER_NUM> gradQueue_;
    TQue<TPosition::VECIN, BUFFER_NUM> selfQueue_;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueue_;
    TBuf<TPosition::VECCALC> tmp0Buf_;
    TBuf<TPosition::VECCALC> tmp1Buf_;
    TBuf<TPosition::VECCALC> tmp2Buf_;
    TBuf<TPosition::VECCALC> compareMaskBuf_;
    LogSigmoidGradGmTensors<T> gmTensors_;
    int64_t blockLength_ = 0;
    int64_t tileLength_ = 0;
};

template <typename T>
class KernelLogSigmoidGradCast {
public:
    __aicore__ inline void Init(GM_ADDR gradOutput, GM_ADDR self, GM_ADDR buffer, GM_ADDR out,
                                const LogsigmoidGradTilingData *tilingData, TPipe *pipe)
    {
        (void)buffer;
        pipe_ = pipe;
        InitBlockTensors(gradOutput, self, out, tilingData, gmTensors_, blockLength_, tileLength_);
        InitBaseQueues<T>(pipe_, tileLength_, gradQueue_, selfQueue_, outQueue_);
        InitCastWorkBuffers<T>(pipe_, tileLength_, gradFp32Buf_, selfFp32Buf_, tmp0Buf_, tmp1Buf_, tmp2Buf_,
                               compareMaskBuf_);
    }

    __aicore__ inline void Process()
    {
        RunTiles<KernelLogSigmoidGradCast<T>, T>(*this, blockLength_, tileLength_);
    }

    __aicore__ inline void ProcessTile(int64_t progress, int64_t validLength, int64_t alignedLength)
    {
        int64_t compareLength = GetCompareLength(validLength);
        CopyInCommon(gradQueue_, selfQueue_, gmTensors_, progress, tileLength_, validLength, alignedLength,
                     compareLength);
        LocalTensor<T> gradOutputLocal = gradQueue_.DeQue<T>();
        LocalTensor<T> selfLocal = selfQueue_.DeQue<T>();
        LocalTensor<T> outLocal = outQueue_.AllocTensor<T>();
        LocalTensor<float> gradFp32 = gradFp32Buf_.Get<float>();
        LocalTensor<float> selfFp32 = selfFp32Buf_.Get<float>();
        LocalTensor<float> tmp0 = tmp0Buf_.Get<float>();
        LocalTensor<float> tmp1 = tmp1Buf_.Get<float>();
        LocalTensor<float> tmp2 = tmp2Buf_.Get<float>();
        LocalTensor<uint8_t> compareMask = compareMaskBuf_.Get<uint8_t>();
        Cast(gradFp32, gradOutputLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(compareLength));
        Cast(selfFp32, selfLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(compareLength));
        PipeBarrier<PIPE_V>();
        RunCoreMath<T>(gradFp32, selfFp32, tmp2, tmp0, tmp1, tmp2, compareMask, compareLength);
        PipeBarrier<PIPE_V>();
        Cast(outLocal, tmp2, RoundMode::CAST_ROUND, static_cast<uint32_t>(validLength));
        outQueue_.EnQue<T>(outLocal);
        ReleaseInputCommon(gradQueue_, selfQueue_, gradOutputLocal, selfLocal);
        CopyOutCommon(outQueue_, gmTensors_, progress, tileLength_, validLength);
    }

private:
    TPipe *pipe_ = nullptr;
    TQue<TPosition::VECIN, BUFFER_NUM> gradQueue_;
    TQue<TPosition::VECIN, BUFFER_NUM> selfQueue_;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueue_;
    TBuf<TPosition::VECCALC> gradFp32Buf_;
    TBuf<TPosition::VECCALC> selfFp32Buf_;
    TBuf<TPosition::VECCALC> tmp0Buf_;
    TBuf<TPosition::VECCALC> tmp1Buf_;
    TBuf<TPosition::VECCALC> tmp2Buf_;
    TBuf<TPosition::VECCALC> compareMaskBuf_;
    LogSigmoidGradGmTensors<T> gmTensors_;
    int64_t blockLength_ = 0;
    int64_t tileLength_ = 0;
};

}  // namespace NsLogsigmoidGrad

#endif
