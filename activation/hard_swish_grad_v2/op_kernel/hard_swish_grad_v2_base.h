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
 * \file hard_swish_grad_v2_base.h
 * \brief hard_swish_grad_v2_base head file
 */
#ifndef HARD_SWISH_GRAD_V2_BASE_H
#define HARD_SWISH_GRAD_V2_BASE_H

#include <type_traits>
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

namespace HardSwishGradV2 {

using namespace AscendC;

constexpr int64_t ONE_REPEAT_ELE_NUM_FP32 = 64;

template <typename T>
class HardSwishGradV2Base {
public:
    TPipe pipe;
    __aicore__ inline HardSwishGradV2Base(){};
    __aicore__ inline void Init(GM_ADDR gradOutput, GM_ADDR self, GM_ADDR out, GM_ADDR workspace,
                                const HardSwishGradV2TilingData* tilingData);
    __aicore__ inline void Process();

protected:
    __aicore__ inline void CopyInAndCast(int64_t inputOffset, int64_t dataCount);
    __aicore__ inline void Compute(int64_t dataCount);
    __aicore__ inline void CastAndCopyOut(int64_t outputOffset, int64_t dataCount);

protected:
    TBuf<QuePosition::VECCALC> ubTBuf;
    LocalTensor<uint8_t> tmpTensor;

    LocalTensor<uint8_t> maskGreater;
    LocalTensor<uint8_t> maskLessThan;

    LocalTensor<T> gradTensor;
    LocalTensor<float> gradTensorFp32;

    LocalTensor<T> selfTensor;
    LocalTensor<float> selfTensorFp32;

    GlobalTensor<T> gradGm;
    GlobalTensor<T> selfGm;
    GlobalTensor<T> outGm;

    int64_t elementNum = 0;
    uint32_t needCoreNumber = 0;
    uint64_t ubSize = 0;
    int64_t elementNumEachCore = 0;
    int32_t blockIdx = 0;

    event_t eventId = EVENT_ID0;
    int32_t pingPongFlag = 0;

    float oneThird = static_cast<float>(0.33333334);
    float oneHalf= static_cast<float>(0.5);

    float negative= static_cast<float>(-3.0);
    float positive = static_cast<float>(3.0);
    float zero= static_cast<float>(0.0);
};

template <typename T>
__aicore__ inline void HardSwishGradV2Base<T>::Init(GM_ADDR gradOutput, GM_ADDR self, GM_ADDR out, GM_ADDR workspace,
                                              const HardSwishGradV2TilingData* tilingData) {
    gradGm.SetGlobalBuffer((__gm__ T*)gradOutput);
    selfGm.SetGlobalBuffer((__gm__ T*)self);
    outGm.SetGlobalBuffer((__gm__ T*)out);

    elementNum = tilingData->elementNum;
    needCoreNumber = tilingData->needCoreNum;
    ubSize = tilingData->ubSize;
    elementNumEachCore = tilingData->elementNumEachCore;

    blockIdx = GetBlockIdx();
    pipe.InitBuffer(ubTBuf, ubSize);
    tmpTensor = ubTBuf.Get<uint8_t>();
}

template <typename T>
__aicore__ inline void HardSwishGradV2Base<T>::Process() {
    if (blockIdx >= needCoreNumber) {
        return;
    }
    
    int64_t totalTimes = elementNum / elementNumEachCore;
    int64_t remain = elementNum % elementNumEachCore;
    if (remain > 0) {
        totalTimes++;
    }
    int64_t loopNum = totalTimes / needCoreNumber;
    int64_t loopRemain = totalTimes % needCoreNumber;
    
    if (loopRemain > 0 && blockIdx < loopRemain) {
        loopNum++;
    }
    int64_t eachCoreStartOffset = loopNum * blockIdx * elementNumEachCore;
    if (loopRemain > 0) {
        if (blockIdx >= loopRemain) {
            eachCoreStartOffset += elementNum % (elementNumEachCore * needCoreNumber);
        }
    }
    
    int64_t calNum = elementNumEachCore;
    int64_t lastCoreNum = loopRemain == 0 ? needCoreNumber - 1 : loopRemain - 1;
    pingPongFlag = 0;
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    for (int64_t i = 0; i < loopNum; i++) {
        eventId = pingPongFlag ? EVENT_ID1 : EVENT_ID0;
        WaitFlag<HardEvent::MTE3_MTE2>(eventId);

        int64_t localOffset = i * elementNumEachCore;
        if (remain > 0 && i == loopNum -1 && blockIdx == lastCoreNum) {
            calNum = remain;
        }
        CopyInAndCast(eachCoreStartOffset + localOffset, calNum);
        Compute(calNum);
        CastAndCopyOut(eachCoreStartOffset + localOffset, calNum);

        SetFlag<HardEvent::MTE3_MTE2>(eventId);
        pingPongFlag = 1 - pingPongFlag;
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}

template <typename T>
__aicore__ inline void HardSwishGradV2Base<T>::CopyInAndCast(int64_t inputOffset, int64_t dataCount) {
    gradTensor = pingPongFlag ? tmpTensor[ubSize / 2].ReinterpretCast<T>() : tmpTensor[0].ReinterpretCast<T>();
    selfTensor = pingPongFlag ? tmpTensor[elementNumEachCore * sizeof(float) + ubSize / 2].ReinterpretCast<T>() :
                              tmpTensor[elementNumEachCore * sizeof(float)].ReinterpretCast<T>();
    DataCopyExtParams dataCopyParams{1, static_cast<uint32_t>(dataCount * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    if (std::is_same_v<T, bfloat16_t> || std::is_same_v<T, half>) {
        DataCopyPad(gradTensor[elementNumEachCore], gradGm[inputOffset], dataCopyParams, padParams);
        DataCopyPad(selfTensor[elementNumEachCore], selfGm[inputOffset], dataCopyParams, padParams);
    } else {
        DataCopyPad(gradTensor, gradGm[inputOffset], dataCopyParams, padParams);
        DataCopyPad(selfTensor, selfGm[inputOffset], dataCopyParams, padParams);
    }

    SetFlag<HardEvent::MTE2_V>(eventId);
    WaitFlag<HardEvent::MTE2_V>(eventId);

    gradTensorFp32 = gradTensor.template ReinterpretCast<float>();
    selfTensorFp32 = selfTensor.template ReinterpretCast<float>();
    if (std::is_same_v<T, bfloat16_t> || std::is_same_v<T, half>) {
        Cast(gradTensorFp32, gradTensor[elementNumEachCore], RoundMode::CAST_NONE, dataCount);
        Cast(selfTensorFp32, selfTensor[elementNumEachCore], RoundMode::CAST_NONE, dataCount);
        PipeBarrier<PIPE_V>();
    }
}

template <typename T>
__aicore__ inline void HardSwishGradV2Base<T>::Compute(int64_t dataCount) {
    int64_t tmpDataCount = (dataCount + ONE_REPEAT_ELE_NUM_FP32 - 1) / ONE_REPEAT_ELE_NUM_FP32 * ONE_REPEAT_ELE_NUM_FP32;

    int64_t elementByte = elementNumEachCore * sizeof(float);
    maskGreater = pingPongFlag ? tmpTensor[elementByte * 2 + ubSize / 2] : tmpTensor[elementByte * 2];
    maskLessThan = pingPongFlag ? tmpTensor[elementByte * 2 + elementByte / 2 + ubSize / 2] :
                                tmpTensor[elementByte * 2 + elementByte / 2];

    // step1
    CompareScalar(maskGreater, selfTensorFp32, negative, CMPMODE::GT, tmpDataCount);
    PipeBarrier<PIPE_V>();

    CompareScalar(maskLessThan, selfTensorFp32, positive , CMPMODE::LT, tmpDataCount);
    PipeBarrier<PIPE_V>();

    // step2
    Muls(selfTensorFp32, selfTensorFp32, oneThird , dataCount);
    PipeBarrier<PIPE_V>();

    Adds(selfTensorFp32, selfTensorFp32, oneHalf, dataCount);
    PipeBarrier<PIPE_V>();

    Mul(selfTensorFp32, gradTensorFp32, selfTensorFp32, dataCount);
    PipeBarrier<PIPE_V>();

    // step3
    Select(selfTensorFp32, maskGreater, selfTensorFp32, zero, SELMODE::VSEL_TENSOR_SCALAR_MODE, dataCount);
    PipeBarrier<PIPE_V>();

    Select(selfTensorFp32, maskLessThan, selfTensorFp32, gradTensorFp32, SELMODE::VSEL_TENSOR_TENSOR_MODE, dataCount);
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void HardSwishGradV2Base<T>::CastAndCopyOut(int64_t outputOffset, int64_t dataCount) {
    if (std::is_same_v<T, half>) {
        Cast(selfTensor, selfTensorFp32, RoundMode::CAST_NONE, dataCount);
        PipeBarrier<PIPE_V>();
    } else if (std::is_same_v<T, bfloat16_t>) {
        Cast(selfTensor, selfTensorFp32, RoundMode::CAST_RINT, dataCount);
        PipeBarrier<PIPE_V>();
    }
    SetFlag<HardEvent::V_MTE3>(eventId);
    WaitFlag<HardEvent::V_MTE3>(eventId);
    DataCopyExtParams dataCopyParams{1, static_cast<uint32_t>(dataCount * sizeof(T)), 0, 0, 0};
    DataCopyPad(outGm[outputOffset], selfTensor, dataCopyParams);
}
}// namespace HardSwishGradV2
#endif