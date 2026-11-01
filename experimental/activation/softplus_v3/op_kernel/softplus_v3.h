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
 * \file softplus_v3.h
 * \brief softplus_v3 kernel head file
 */

#ifndef SOFTPLUS_V3_H
#define SOFTPLUS_V3_H

#include <type_traits>
#include "kernel_operator.h"

namespace SoftplusV3 {

using namespace AscendC;

constexpr int32_t MAX_UB_SIZE = 184 * 1024;
constexpr int32_t ONE_BLOCK_SIZE = 32;

template <typename T>
class SoftplusV3ND {
public:
    TPipe pipe;
    __aicore__ inline SoftplusV3ND(){};
    __aicore__ inline void Init(GM_ADDR in0, GM_ADDR out, GM_ADDR workspace, const SoftplusV3TilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t offset, DataCopyExtParams dataCopyParams);
    __aicore__ inline void Compute(int64_t dataCount);
    __aicore__ inline void CopyOut(int64_t offset, DataCopyExtParams dataCopyParams, int64_t dataCount);

private:
    TBuf<QuePosition::VECCALC> ubTBuf;
    LocalTensor<uint8_t> tmpTensor;
    LocalTensor<T> xbuf0;

    GlobalTensor<T> outputGm;
    GlobalTensor<T> inputGm0;

    int32_t totalNum;
    int32_t tileNum;
    int32_t tileTail;
    int32_t PPMaxCalNum;
    uint32_t needCoreNum;
    float beta;
    float threshold;

    int32_t blockIdx;
    event_t eventId = EVENT_ID0;
    int32_t pingPongFlag = 0;
};

template <typename T>
__aicore__ inline void SoftplusV3ND<T>::Init(GM_ADDR in0, GM_ADDR out, GM_ADDR workspace,
                                             const SoftplusV3TilingData* tilingData)
{
    inputGm0.SetGlobalBuffer((__gm__ T*)in0);
    outputGm.SetGlobalBuffer((__gm__ T*)out);

    totalNum = tilingData->totalNum;
    tileNum = tilingData->tileNum;
    tileTail = tilingData->tileTail;
    PPMaxCalNum = tilingData->PPMaxCalNum;
    needCoreNum = tilingData->needCoreNum;
    beta = tilingData->beta;
    threshold = tilingData->threshold;

    blockIdx = GetBlockIdx();
    pipe.InitBuffer(ubTBuf, MAX_UB_SIZE);
    tmpTensor = ubTBuf.Get<uint8_t>();
    xbuf0 = tmpTensor[4 * PPMaxCalNum * sizeof(float)].ReinterpretCast<T>();
}

template <typename T>
__aicore__ inline void SoftplusV3ND<T>::Process()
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
__aicore__ inline void SoftplusV3ND<T>::CopyIn(int64_t offset, DataCopyExtParams dataCopyParams)
{
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(xbuf0, inputGm0[offset], dataCopyParams, padParams);
    SetFlag<HardEvent::MTE2_V>(eventId);
    WaitFlag<HardEvent::MTE2_V>(eventId);
}

template <typename T>
__aicore__ inline void SoftplusV3ND<T>::Compute(int64_t dataCount)
{
    LocalTensor<uint8_t> base = tmpTensor[0];
    LocalTensor<float> xf = base[0].ReinterpretCast<float>();
    LocalTensor<float> yf = base[1 * PPMaxCalNum * sizeof(float)].ReinterpretCast<float>();
    LocalTensor<float> tmp1 = base[2 * PPMaxCalNum * sizeof(float)].ReinterpretCast<float>();
    LocalTensor<float> tmp2 = base[3 * PPMaxCalNum * sizeof(float)].ReinterpretCast<float>();
    (void)tileNum;
    (void)tileTail;
    // out = (beta*x > threshold) ? x : log(1 + exp(beta*x)) / beta
    LocalTensor<uint8_t> maskBuf = base[4 * PPMaxCalNum * sizeof(float)];
    Cast(xf, xbuf0, RoundMode::CAST_NONE, dataCount);
    PipeBarrier<PIPE_V>();
    Muls(tmp1, xf, beta, dataCount);
    PipeBarrier<PIPE_V>();
    Compare(maskBuf, tmp1, threshold, CMPMODE::GT, dataCount);
    PipeBarrier<PIPE_V>();
    Exp(tmp2, tmp1, dataCount);
    PipeBarrier<PIPE_V>();
    Adds(tmp2, tmp2, 1.0f, dataCount);
    PipeBarrier<PIPE_V>();
    Ln(tmp2, tmp2, dataCount);
    PipeBarrier<PIPE_V>();
    Muls(tmp2, tmp2, 1.0f / beta, dataCount);
    PipeBarrier<PIPE_V>();
    Select(yf, maskBuf, xf, tmp2, SELMODE::VSEL_TENSOR_TENSOR_MODE, dataCount);
    PipeBarrier<PIPE_V>();

    SetFlag<HardEvent::V_MTE3>(eventId);
    WaitFlag<HardEvent::V_MTE3>(eventId);
}

template <typename T>
__aicore__ inline void SoftplusV3ND<T>::CopyOut(int64_t offset, DataCopyExtParams dataCopyParams, int64_t dataCount)
{
    constexpr int kYOff = 1;
    LocalTensor<T> yOut = tmpTensor[kYOff * PPMaxCalNum * sizeof(float)].ReinterpretCast<T>();
    if constexpr (!std::is_same_v<T, float>) {
        Cast(yOut, tmpTensor[kYOff * PPMaxCalNum * sizeof(float)].ReinterpretCast<float>(), RoundMode::CAST_RINT,
             dataCount);
        PipeBarrier<PIPE_V>();
    }
    DataCopyPad(outputGm[offset], yOut, dataCopyParams);
    SetFlag<HardEvent::MTE3_MTE2>(eventId);
}

} // namespace SoftplusV3

#endif
