/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file huber_loss_v2.h
 * \brief huber_loss_v2 kernel head file
 */

#ifndef HUBER_LOSS_V2_H
#define HUBER_LOSS_V2_H

#include <type_traits>
#include "kernel_operator.h"

namespace HuberLossV2 {

using namespace AscendC;

constexpr int32_t MAX_UB_SIZE = 184 * 1024;
constexpr int32_t ONE_BLOCK_SIZE = 32;

template <typename T>
class HuberLossV2ND {
public:
    TPipe pipe;
    __aicore__ inline HuberLossV2ND(){};
    __aicore__ inline void Init(GM_ADDR in0, GM_ADDR in1, GM_ADDR out, GM_ADDR workspace,
                                const HuberLossV2TilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t offset, DataCopyExtParams dataCopyParams);
    __aicore__ inline void Compute(int64_t dataCount);
    __aicore__ inline void CopyOut(int64_t offset, DataCopyExtParams dataCopyParams, int64_t dataCount);

private:
    TBuf<QuePosition::VECCALC> ubTBuf;
    LocalTensor<uint8_t> tmpTensor;
    LocalTensor<T> xbuf0;
    LocalTensor<T> xbuf1;

    GlobalTensor<T> outputGm;
    GlobalTensor<T> inputGm0;
    GlobalTensor<T> inputGm1;

    int32_t totalNum;
    int32_t tileNum;
    int32_t tileTail;
    int32_t PPMaxCalNum;
    uint32_t needCoreNum;
    float param;

    int32_t blockIdx;
    event_t eventId = EVENT_ID0;
    int32_t pingPongFlag = 0;
};

template <typename T>
__aicore__ inline void HuberLossV2ND<T>::Init(GM_ADDR in0, GM_ADDR in1, GM_ADDR out, GM_ADDR workspace,
                                              const HuberLossV2TilingData* tilingData)
{
    inputGm0.SetGlobalBuffer((__gm__ T*)in0);
    inputGm1.SetGlobalBuffer((__gm__ T*)in1);
    outputGm.SetGlobalBuffer((__gm__ T*)out);

    totalNum = tilingData->totalNum;
    tileNum = tilingData->tileNum;
    tileTail = tilingData->tileTail;
    PPMaxCalNum = tilingData->PPMaxCalNum;
    needCoreNum = tilingData->needCoreNum;
    param = tilingData->param;

    blockIdx = GetBlockIdx();
    pipe.InitBuffer(ubTBuf, MAX_UB_SIZE);
    tmpTensor = ubTBuf.Get<uint8_t>();
    xbuf0 = tmpTensor[4 * PPMaxCalNum * sizeof(float)].ReinterpretCast<T>();
    xbuf1 = tmpTensor[5 * PPMaxCalNum * sizeof(float)].ReinterpretCast<T>();
}

template <typename T>
__aicore__ inline void HuberLossV2ND<T>::Process()
{
    if (blockIdx >= static_cast<int32_t>(needCoreNum)) {
        return;
    }
    int32_t perCore = tileNum * PPMaxCalNum + tileTail;
    int32_t myStart = blockIdx * perCore;
    int32_t myTotal = (myStart + perCore > totalNum) ? (totalNum - myStart) : perCore;
    if (myTotal <= 0) {
        return;
    }
    int32_t fullTiles = myTotal / PPMaxCalNum;
    int32_t remain = myTotal % PPMaxCalNum;

    // Single-buffer pipeline: the output UB range is rewritten by every Compute
    // round, so the MTE3_V handshake uses one fixed event id (not the ping-pong
    // ids). Preset the flag so the first Compute()'s WaitFlag pairs with a
    // completed (no-op) MTE3.
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);

    for (int32_t i = 0; i < fullTiles; i++) {
        int64_t offset = static_cast<int64_t>(myStart) + static_cast<int64_t>(i) * PPMaxCalNum;
        eventId = pingPongFlag ? EVENT_ID1 : EVENT_ID0;
        DataCopyExtParams dataCopyParams{1, static_cast<uint32_t>(PPMaxCalNum * sizeof(T)), 0, 0, 0};
        CopyIn(offset, dataCopyParams);
        Compute(PPMaxCalNum);
        CopyOut(offset, dataCopyParams, PPMaxCalNum);
        pingPongFlag = 1 - pingPongFlag;
    }
    if (remain > 0) {
        int64_t offset = static_cast<int64_t>(myStart) + static_cast<int64_t>(fullTiles) * PPMaxCalNum;
        eventId = pingPongFlag ? EVENT_ID1 : EVENT_ID0;
        DataCopyExtParams dataCopyParams{1, static_cast<uint32_t>(remain * sizeof(T)), 0, 0, 0};
        CopyIn(offset, dataCopyParams);
        Compute(remain);
        CopyOut(offset, dataCopyParams, remain);
        pingPongFlag = 1 - pingPongFlag;
    }
}

template <typename T>
__aicore__ inline void HuberLossV2ND<T>::CopyIn(int64_t offset, DataCopyExtParams dataCopyParams)
{
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(xbuf0, inputGm0[offset], dataCopyParams, padParams);
    DataCopyPad(xbuf1, inputGm1[offset], dataCopyParams, padParams);
    SetFlag<HardEvent::MTE2_V>(eventId);
    WaitFlag<HardEvent::MTE2_V>(eventId);
}

template <typename T>
__aicore__ inline void HuberLossV2ND<T>::Compute(int64_t dataCount)
{
    LocalTensor<uint8_t> base = tmpTensor[0];
    LocalTensor<float> xf = base[0].ReinterpretCast<float>();
    LocalTensor<float> yf2 = base[PPMaxCalNum * sizeof(float)].ReinterpretCast<float>();
    LocalTensor<float> yf = base[2 * PPMaxCalNum * sizeof(float)].ReinterpretCast<float>();
    LocalTensor<float> tmp1 = base[3 * PPMaxCalNum * sizeof(float)].ReinterpretCast<float>();
    LocalTensor<float> tmp2 = base[4 * PPMaxCalNum * sizeof(float)].ReinterpretCast<float>();
    (void)tileNum;
    (void)tileTail;
    // Pair with the MTE3_V flag set in CopyOut(): wait until the previous round's
    // DataCopyPad has finished reading the output range before any V write
    // touches it. Fixed EVENT_ID0: the buffer is single-buffered, ping-pong event
    // ids would make this Wait target the round-before-last copy.
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    Cast(xf, xbuf0, RoundMode::CAST_NONE, dataCount);
    PipeBarrier<PIPE_V>();
    Cast(yf2, xbuf1, RoundMode::CAST_NONE, dataCount);
    PipeBarrier<PIPE_V>();
    // piecewise: out = 0.5*d^2 if |d| < delta else delta*(|d| - 0.5*delta)
    // implemented as m = min(|d|, delta); out = m*(|d| - 0.5*m)
    Sub(tmp1, xf, yf2, dataCount);
    PipeBarrier<PIPE_V>();
    Abs(tmp2, tmp1, dataCount);
    PipeBarrier<PIPE_V>();
    Mins(yf, tmp2, param, dataCount);
    PipeBarrier<PIPE_V>();
    Axpy(tmp2, yf, -0.5f, dataCount);
    PipeBarrier<PIPE_V>();
    Mul(yf, yf, tmp2, dataCount);
    PipeBarrier<PIPE_V>();

    SetFlag<HardEvent::V_MTE3>(eventId);
    WaitFlag<HardEvent::V_MTE3>(eventId);
}

template <typename T>
__aicore__ inline void HuberLossV2ND<T>::CopyOut(int64_t offset, DataCopyExtParams dataCopyParams, int64_t dataCount)
{
    // yf lives at slot 2. For fp16/bf16 the cast destination must not alias the
    // float source (in-place Cast overlaps dst with src), so cast into the free
    // slot 7 (tiling budgets CALC_BUF_NUM=8 slots, 0-6 are in use).
    constexpr int kYOff = 2;
    constexpr int kOutOff = 7;
    LocalTensor<T> yOut = tmpTensor[kOutOff * PPMaxCalNum * sizeof(float)].ReinterpretCast<T>();
    if constexpr (!std::is_same_v<T, float>) {
        Cast(yOut, tmpTensor[kYOff * PPMaxCalNum * sizeof(float)].ReinterpretCast<float>(), RoundMode::CAST_RINT,
             dataCount);
        PipeBarrier<PIPE_V>();
    } else {
        yOut = tmpTensor[kYOff * PPMaxCalNum * sizeof(float)].ReinterpretCast<T>();
    }
    DataCopyPad(outputGm[offset], yOut, dataCopyParams);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
}

} // namespace HuberLossV2

#endif
