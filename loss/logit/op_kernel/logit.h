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
 * \file logit.h
 * \brief
 */

#ifndef LOGIT_H
#define LOGIT_H

#include <type_traits>
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

namespace Logit {

using namespace AscendC;

constexpr int64_t MAX_UB_SIZE = 192 * 1024;
constexpr int64_t PP_ELEMENT_NUM = 8 * 1024;
constexpr int64_t ONE_REPEAT_ELE_NUM_FP32 = 64;

template <typename T>
class LogitND
{
public:
    TPipe pipe;
    __aicore__ inline LogitND(){};
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR output, GM_ADDR workspace, const LogitTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyInAndCast(int64_t inputOffset, int64_t dataCount);
    __aicore__ inline void ComputeStepOne(int64_t dataCount);
    __aicore__ inline void ComputeStepTwo(int64_t dataCount);
    __aicore__ inline void CastAndCopyOut(int64_t outputOffset, int64_t dataCount);

private:
    TBuf<QuePosition::VECCALC> ubTBuf;
    LocalTensor<uint8_t> tmpTensor;

    LocalTensor<uint8_t> selMaskOne;
    LocalTensor<uint8_t> selMaskTwo;
    LocalTensor<uint8_t> selMaskThree;

    LocalTensor<T> x1Tmp;
    LocalTensor<T> x2Tmp;

    LocalTensor<T> x1Tensor;
    LocalTensor<T> x2Tensor;

    LocalTensor<float> x1TensorFp32;
    LocalTensor<float> x2TensorFp32;

    GlobalTensor<T> inputGm;
    GlobalTensor<T> outputGm;

    int64_t elementNum;
    uint64_t needCoreNumber;
    int64_t blockIdx;
    float eps;

    event_t eventId = EVENT_ID0;
    int64_t pingPongFlag = 0;
};

template <typename T>
__aicore__ inline void LogitND<T>::Init(
    GM_ADDR input, GM_ADDR output, GM_ADDR workspace, const LogitTilingData* tilingData)
{
    inputGm.SetGlobalBuffer((__gm__ T*)input);
    outputGm.SetGlobalBuffer((__gm__ T*)output);

    eps = tilingData->eps;
    elementNum = tilingData->elementNum;
    needCoreNumber = tilingData->needCoreNum;

    blockIdx = GetBlockIdx();
    pipe.InitBuffer(ubTBuf, MAX_UB_SIZE);
    tmpTensor = ubTBuf.Get<uint8_t>();
}

template <typename T>
__aicore__ inline void LogitND<T>::Process()
{
    if (blockIdx >= needCoreNumber) {
        return;
    }

    int64_t totalTimes = elementNum / PP_ELEMENT_NUM;
    int64_t remain = elementNum % PP_ELEMENT_NUM;
    if (remain > 0) {
        totalTimes++;
    }
    int64_t loopNum = totalTimes / needCoreNumber;
    int64_t loopRemain = totalTimes % needCoreNumber;

    if (loopRemain > 0 && blockIdx < loopRemain) {
        loopNum++;
    }
    int64_t eachCoreStartOffset = loopNum * blockIdx * PP_ELEMENT_NUM;
    if (loopRemain > 0) {
        if (blockIdx >= loopRemain) {
            eachCoreStartOffset += elementNum % (PP_ELEMENT_NUM * needCoreNumber);
        }
    }

    int64_t calNum = PP_ELEMENT_NUM;
    int64_t lastCoreNum = loopRemain == 0 ? needCoreNumber - 1 : loopRemain - 1;
    pingPongFlag = 0;
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    for (int64_t i = 0; i < loopNum; i++) {
        int64_t localOffset = i * PP_ELEMENT_NUM;

        // 最后一轮的最后一个核处理余数
        if (remain > 0 && i == loopNum - 1 && blockIdx == lastCoreNum) {
            calNum = remain;
        }
        eventId = pingPongFlag ? EVENT_ID1 : EVENT_ID0;
        CopyInAndCast(eachCoreStartOffset + localOffset, calNum);

        if (eps >= 0) {
            ComputeStepOne(calNum);
        }
        ComputeStepTwo(calNum);
        CastAndCopyOut(eachCoreStartOffset + localOffset, calNum);
        pingPongFlag = 1 - pingPongFlag;
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}

template <typename T>
__aicore__ inline void LogitND<T>::CopyInAndCast(int64_t inputOffset, int64_t dataCount)
{
    x1Tensor = pingPongFlag ? tmpTensor[MAX_UB_SIZE / 2].ReinterpretCast<T>() : tmpTensor[0].ReinterpretCast<T>();
    x2Tensor = pingPongFlag ? tmpTensor[PP_ELEMENT_NUM * sizeof(float) + MAX_UB_SIZE / 2].ReinterpretCast<T>() :
                              tmpTensor[PP_ELEMENT_NUM * sizeof(float)].ReinterpretCast<T>();
    WaitFlag<HardEvent::MTE3_MTE2>(eventId);

    DataCopyExtParams dataCopyParams{1, static_cast<uint32_t>(dataCount * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    if (std::is_same_v<T, bfloat16_t> || std::is_same_v<T, half>) {
        int64_t elementByte = PP_ELEMENT_NUM * sizeof(T);
        x1Tmp = pingPongFlag ? tmpTensor[elementByte + MAX_UB_SIZE / 2].ReinterpretCast<T>() :
                               tmpTensor[elementByte].ReinterpretCast<T>();
        x2Tmp = pingPongFlag ?
                    tmpTensor[elementByte + PP_ELEMENT_NUM * sizeof(float) + MAX_UB_SIZE / 2].ReinterpretCast<T>() :
                    tmpTensor[elementByte + PP_ELEMENT_NUM * sizeof(float)].ReinterpretCast<T>();
        DataCopyPad(x1Tmp, inputGm[inputOffset], dataCopyParams, padParams);

    } else {
        DataCopyPad(x1Tensor, inputGm[inputOffset], dataCopyParams, padParams);
    }

    SetFlag<HardEvent::MTE2_V>(eventId);
    WaitFlag<HardEvent::MTE2_V>(eventId);

    x1TensorFp32 = x1Tensor.template ReinterpretCast<float>();
    x2TensorFp32 = x2Tensor.template ReinterpretCast<float>();
    if (std::is_same_v<T, bfloat16_t> || std::is_same_v<T, half>) {
        Cast(x1TensorFp32, x1Tmp, RoundMode::CAST_NONE, dataCount);
    }
}

template <typename T>
__aicore__ inline void LogitND<T>::ComputeStepOne(int64_t dataCount)
{
    // 对x用eps进行处理
    int64_t elementByte = PP_ELEMENT_NUM * sizeof(float);
    float nanValue = sqrt(static_cast<float>(-1.0));
    selMaskOne = pingPongFlag ? tmpTensor[elementByte * 2 + MAX_UB_SIZE / 2] : tmpTensor[elementByte * 2];
    selMaskTwo = pingPongFlag ? tmpTensor[elementByte * 2 + elementByte / 2 + MAX_UB_SIZE / 2] :
                                tmpTensor[elementByte * 2 + elementByte / 2];
    selMaskThree = x2TensorFp32.template ReinterpretCast<uint8_t>();

    float hi = static_cast<float>(1.0) - eps;
    auto tmpDataCount = (dataCount + ONE_REPEAT_ELE_NUM_FP32 - 1) / ONE_REPEAT_ELE_NUM_FP32 * ONE_REPEAT_ELE_NUM_FP32;
    Compare(selMaskThree, x1TensorFp32, x1TensorFp32, CMPMODE::EQ, tmpDataCount);
    PipeBarrier<PIPE_V>();

    CompareScalar(selMaskOne, x1TensorFp32, (float)eps, CMPMODE::GE, tmpDataCount);
    PipeBarrier<PIPE_V>();

    CompareScalar(selMaskTwo, x1TensorFp32, (float)hi, CMPMODE::LE, tmpDataCount);
    PipeBarrier<PIPE_V>();

    Select(x1TensorFp32, selMaskTwo, x1TensorFp32, (float)hi, SELMODE::VSEL_TENSOR_SCALAR_MODE, dataCount);
    PipeBarrier<PIPE_V>();

    Select(x1TensorFp32, selMaskOne, x1TensorFp32, (float)eps, SELMODE::VSEL_TENSOR_SCALAR_MODE, dataCount);
    PipeBarrier<PIPE_V>();

    Select(x1TensorFp32, selMaskThree, x1TensorFp32, (float)nanValue, SELMODE::VSEL_TENSOR_SCALAR_MODE, dataCount);
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void LogitND<T>::ComputeStepTwo(int64_t dataCount)
{
    Muls(x2TensorFp32, x1TensorFp32, float(-1.0), dataCount);
    PipeBarrier<PIPE_V>();
    Adds(x2TensorFp32, x2TensorFp32, float(1.0), dataCount);
    PipeBarrier<PIPE_V>();
    Div(x1TensorFp32, x1TensorFp32, x2TensorFp32, dataCount);
    PipeBarrier<PIPE_V>();
    Ln(x1TensorFp32, x1TensorFp32, dataCount);
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void LogitND<T>::CastAndCopyOut(int64_t outputOffset, int64_t dataCount)
{
    if (std::is_same_v<T, half>) {
        Cast(x1Tensor, x1TensorFp32, RoundMode::CAST_NONE, dataCount);
    } else if (std::is_same_v<T, bfloat16_t>) {
        Cast(x1Tensor, x1TensorFp32, RoundMode::CAST_RINT, dataCount);
    }
    SetFlag<HardEvent::V_MTE3>(eventId);
    WaitFlag<HardEvent::V_MTE3>(eventId);
    DataCopyExtParams dataCopyParams{1, static_cast<uint32_t>(dataCount * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGm[outputOffset], x1Tensor, dataCopyParams);
    SetFlag<HardEvent::MTE3_MTE2>(eventId);
}

} // namespace Logit

// 增加int16 int8 uint8的logit实现
namespace NsLogit {

using namespace AscendC;

constexpr int32_t DOUBLE_BUFFER_NUM = 2;
constexpr int32_t SINGLE_BUFFER_NUM = 1;

template <typename T>
class KernelLogit {
public:
    __aicore__ inline KernelLogit(){};

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR output, GM_ADDR workspace, const LogitTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);
    __aicore__ inline void ComputeUint8(int32_t progress);
    __aicore__ inline void ComputeInt8(int32_t progress);
    __aicore__ inline void ComputeInt16(int32_t progress);
private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, DOUBLE_BUFFER_NUM> inQueueX;
    AscendC::TQue<AscendC::TPosition::VECOUT, DOUBLE_BUFFER_NUM> outQueueY;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpQueue0, tmpQueue1, tmpQueue2, tmpQueueMask1, tmpQueueMask2, tmpQueueMask3;

    AscendC::GlobalTensor<T> inputGm, outGm;
    uint64_t coreDataNum = 0;
    uint64_t tileNum = 0;
    uint64_t tileDataNum = 0;
    uint64_t tailDataNum = 0;
    uint64_t processDataNum = 0;

    float eps = 0.0f;
    float hi = 0.0f;
};

template <typename T>
__aicore__ inline void KernelLogit<T>::Init(GM_ADDR input, GM_ADDR output, GM_ADDR workspace, const LogitTilingData* tilingData)
{
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
    uint64_t coreId = AscendC::GetBlockIdx();
    uint64_t globalBufferIndex = tilingData->bigCoreDataNum * coreId;
    this->tileDataNum = tilingData->tileDataNum;
    // default open double buffer
    uint64_t BUFFER_NUM = DOUBLE_BUFFER_NUM;
    if (tilingData->bufferOpen == 0) {
        BUFFER_NUM = SINGLE_BUFFER_NUM;
    }
    if (coreId < tilingData->tailBlockNum) {
        this->coreDataNum = tilingData->bigCoreDataNum;
        this->tileNum = tilingData->finalBigTileNum;
        this->tailDataNum = tilingData->bigTailDataNum;
    } else {
        this->coreDataNum = tilingData->smallCoreDataNum;
        this->tileNum = tilingData->finalSmallTileNum;
        this->tailDataNum = tilingData->smallTailDataNum;
        globalBufferIndex -= (tilingData->bigCoreDataNum - tilingData->smallCoreDataNum) * (coreId - tilingData->tailBlockNum);
    }
    inputGm.SetGlobalBuffer((__gm__ T *)input + globalBufferIndex, this->coreDataNum);
    outGm.SetGlobalBuffer((__gm__ T *)output + globalBufferIndex, this->coreDataNum);

    pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileDataNum * sizeof(T));
    pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileDataNum * sizeof(T));
    
    pipe.InitBuffer(tmpQueueMask1, this->tileDataNum * sizeof(uint8_t));
    pipe.InitBuffer(tmpQueueMask2, this->tileDataNum * sizeof(uint8_t));
    pipe.InitBuffer(tmpQueueMask3, this->tileDataNum * sizeof(uint8_t));

    pipe.InitBuffer(tmpQueue0, this->tileDataNum * sizeof(float));
    pipe.InitBuffer(tmpQueue1, this->tileDataNum * sizeof(float));

    if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>) {
        pipe.InitBuffer(tmpQueue2, this->tileDataNum * sizeof(half));
    }
    this->eps = tilingData->eps;
    this->hi = static_cast<float>(1.0) - (this->eps);
}

template <typename T>
__aicore__ inline void KernelLogit<T>::CopyIn(int32_t progress)
{
    AscendC::LocalTensor<T> xLocal = inQueueX.AllocTensor<T>();
    AscendC::DataCopy(xLocal, inputGm[progress * this->tileDataNum], this->processDataNum);
    inQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void KernelLogit<T>::CopyOut(int32_t progress)
{
    AscendC::LocalTensor<T> outLocal = outQueueY.DeQue<T>();
    AscendC::DataCopy(outGm[progress * this->tileDataNum], outLocal, this->processDataNum);
    outQueueY.FreeTensor(outLocal);
}

template <typename T>
__aicore__ inline void KernelLogit<T>::Compute(int32_t progress)
{
    AscendC::LocalTensor<uint8_t> mask1Local = tmpQueueMask1.AllocTensor<uint8_t>();
    AscendC::LocalTensor<uint8_t> mask2Local = tmpQueueMask2.AllocTensor<uint8_t>();
    AscendC::LocalTensor<uint8_t> mask3Local = tmpQueueMask3.AllocTensor<uint8_t>();
    AscendC::LocalTensor<float> tmp0Local = tmpQueue0.AllocTensor<float>();
    AscendC::LocalTensor<float> tmp1Local = tmpQueue1.AllocTensor<float>();

    AscendC::LocalTensor<T> xLocal = inQueueX.DeQue<T>();
    AscendC::LocalTensor<T> outLocal = outQueueY.AllocTensor<T>();
    float nanValue = sqrt(static_cast<float>(-1.0));
    CastOne(progress);
    ComputeTwo(progress);
    CastThree(progress);
    outQueueY.EnQue<T>(outLocal);
    inQueueX.FreeTensor(xLocal);
}
template <typename T>
__aicore__ inline void KernelLogit<T>::CastOne(int32_t progress) {
    if constexpr (std::is_same_v<T, int16_t>) {
        AscendC::Cast(tmp0Local, xLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
    } else if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>) {
        AscendC::LocalTensor<half> tmp2Local = tmpQueue2.AllocTensor<half>();
        AscendC::Cast(tmp2Local, xLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        AscendC::Cast(tmp0Local, tmp2Local, AscendC::RoundMode::CAST_NONE, this->processDataNum);  
    }
}
template <typename T>
__aicore__ inline void KernelLogit<T>::CastThree(int32_t progress) {
    if constexpr (std::is_same_v<T, int16_t>) {
        AscendC::Cast(outLocal, tmp1Local, AscendC::RoundMode::CAST_TRUNC, this->processDataNum);
    } else if constexpr (std::is_same_v<T, int8_t>) {
        AscendC::Cast(tmp2Local, tmp1Local, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        AscendC::Cast(outLocal, tmp2Local, AscendC::RoundMode::CAST_TRUNC, this->processDataNum);
    } else if constexpr (std::is_same_v<T, uint8_t>) {
        AscendC::Cast(tmp0Local.ReinterpretCast<int32_t>(), tmp1Local, AscendC::RoundMode::CAST_TRUNC, this->processDataNum);
        AscendC::ShiftLeft(tmp1Local.ReinterpretCast<uint32_t>(), tmp0Local.ReinterpretCast<uint32_t>(), static_cast<uint32_t>(24), this->processDataNum);
        AscendC::ShiftRight(tmp0Local.ReinterpretCast<uint32_t>(), tmp1Local.ReinterpretCast<uint32_t>(), static_cast<uint32_t>(24), this->processDataNum);
        AscendC::Cast(tmp1Local, tmp0Local.ReinterpretCast<int32_t>(), AscendC::RoundMode::CAST_NONE, this->processDataNum);
        AscendC::Cast(tmp2Local, tmp1Local, AscendC::RoundMode::CAST_NONE, this->processDataNum);     
        AscendC::Cast(outLocal, tmp2Local, AscendC::RoundMode::CAST_TRUNC, this->processDataNum); 
    }
}
/*
template <typename T>
__aicore__ inline void KernelLogit<T>::ComputeUint8(int32_t progress) {
    AscendC::LocalTensor<uint8_t> xLocal = inQueueX.DeQue<uint8_t>();
    AscendC::LocalTensor<uint8_t> outLocal = outQueueY.AllocTensor<uint8_t>();
    AscendC::LocalTensor<float> tmp0Local = tmpQueue0.AllocTensor<float>();
    AscendC::LocalTensor<float> tmp1Local = tmpQueue1.AllocTensor<float>();
    AscendC::LocalTensor<half> tmp2Local = tmpQueue2.AllocTensor<half>();

    AscendC::LocalTensor<uint8_t> mask1Local = tmpQueueMask1.AllocTensor<uint8_t>();
    AscendC::LocalTensor<uint8_t> mask2Local = tmpQueueMask2.AllocTensor<uint8_t>();
    AscendC::LocalTensor<uint8_t> mask3Local = tmpQueueMask3.AllocTensor<uint8_t>();
    AscendC::Cast(tmp2Local, xLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
    AscendC::Cast(tmp0Local, tmp2Local, AscendC::RoundMode::CAST_NONE, this->processDataNum);  
    PipeBarrier<PIPE_V>();    
    float nanValue = sqrt(static_cast<float>(-1.0));
    AscendC::Compare(mask1Local, tmp0Local, tmp0Local, CMPMODE::EQ, this->processDataNum);
    AscendC::Duplicate(tmp1Local, static_cast<float>(eps), this->processDataNum);
    AscendC::Compare(mask2Local, tmp0Local, tmp1Local, CMPMODE::GE, this->processDataNum);
    AscendC::Duplicate(tmp1Local, static_cast<float>(hi), this->processDataNum);
    AscendC::Compare(mask3Local, tmp0Local, tmp1Local, CMPMODE::LE, this->processDataNum);
    AscendC::Select(tmp0Local, mask3Local, tmp0Local, (float)hi, SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
    AscendC::Select(tmp0Local, mask2Local, tmp0Local, (float)eps, SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
    AscendC::Select(tmp0Local, mask1Local, tmp0Local, (float)nanValue, SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);   
    AscendC::Muls(tmp1Local, tmp0Local, float(-1.0), this->processDataNum);    
    PipeBarrier<PIPE_V>();  
    AscendC::Adds(tmp1Local, tmp1Local, float(1.0), this->processDataNum);    
    AscendC::Div(tmp0Local, tmp0Local, tmp1Local, this->processDataNum);     
    AscendC::Ln(tmp1Local, tmp0Local, this->processDataNum);
    // 只保留低八位
    AscendC::Cast(tmp0Local.ReinterpretCast<int32_t>(), tmp1Local, AscendC::RoundMode::CAST_TRUNC, this->processDataNum);
    AscendC::ShiftLeft(tmp1Local.ReinterpretCast<uint32_t>(), tmp0Local.ReinterpretCast<uint32_t>(), static_cast<uint32_t>(24), this->processDataNum);
    AscendC::ShiftRight(tmp0Local.ReinterpretCast<uint32_t>(), tmp1Local.ReinterpretCast<uint32_t>(), static_cast<uint32_t>(24), this->processDataNum);
    AscendC::Cast(tmp1Local, tmp0Local.ReinterpretCast<int32_t>(), AscendC::RoundMode::CAST_NONE, this->processDataNum);
    AscendC::Cast(tmp2Local, tmp1Local, AscendC::RoundMode::CAST_NONE, this->processDataNum);     
    AscendC::Cast(outLocal, tmp2Local, AscendC::RoundMode::CAST_TRUNC, this->processDataNum);       
    outQueueY.EnQue<uint8_t>(outLocal);
    inQueueX.FreeTensor(xLocal);
}
*/
template <typename T>
__aicore__ inline void KernelLogit<T>::ComputeTwo(int32_t progress) {
    AscendC::Compare(mask1Local, tmp0Local, tmp0Local, CMPMODE::EQ, this->processDataNum);
    AscendC::Duplicate(tmp1Local, static_cast<float>(eps), this->processDataNum);
    AscendC::Compare(mask2Local, tmp0Local, tmp1Local, CMPMODE::GE, this->processDataNum);
    AscendC::Duplicate(tmp1Local, static_cast<float>(hi), this->processDataNum);
    AscendC::Compare(mask3Local, tmp0Local, tmp1Local, CMPMODE::LE, this->processDataNum);
    AscendC::Select(tmp0Local, mask3Local, tmp0Local, (float)hi, SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
    AscendC::Select(tmp0Local, mask2Local, tmp0Local, (float)eps, SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
    AscendC::Select(tmp0Local, mask1Local, tmp0Local, (float)nanValue, SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
    AscendC::Muls(tmp1Local, tmp0Local, float(-1.0), this->processDataNum);
    AscendC::Adds(tmp1Local, tmp1Local, float(1.0), this->processDataNum);
    AscendC::Div(tmp0Local, tmp0Local, tmp1Local, this->processDataNum);
    AscendC::Ln(tmp1Local, tmp0Local, this->processDataNum);
}
/*
template <typename T>
__aicore__ inline void KernelLogit<T>::ComputeInt8(int32_t progress) {
    AscendC::LocalTensor<int8_t> xLocal = inQueueX.DeQue<int8_t>();
    AscendC::LocalTensor<int8_t> outLocal = outQueueY.AllocTensor<int8_t>();
    AscendC::LocalTensor<float> tmp0Local = tmpQueue0.AllocTensor<float>();
    AscendC::LocalTensor<float> tmp1Local = tmpQueue1.AllocTensor<float>();
    AscendC::LocalTensor<half> tmp2Local = tmpQueue2.AllocTensor<half>();
    
    AscendC::LocalTensor<uint8_t> mask1Local = tmpQueueMask1.AllocTensor<uint8_t>();
    AscendC::LocalTensor<uint8_t> mask2Local = tmpQueueMask2.AllocTensor<uint8_t>();
    AscendC::LocalTensor<uint8_t> mask3Local = tmpQueueMask3.AllocTensor<uint8_t>();
    AscendC::Cast(tmp2Local, xLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
    AscendC::Cast(tmp0Local, tmp2Local, AscendC::RoundMode::CAST_NONE, this->processDataNum);
    float nanValue = sqrt(static_cast<float>(-1.0));
    AscendC::Compare(mask1Local, tmp0Local, tmp0Local, CMPMODE::EQ, this->processDataNum);
    AscendC::Duplicate(tmp1Local, static_cast<float>(eps), this->processDataNum);
    AscendC::Compare(mask2Local, tmp0Local, tmp1Local, CMPMODE::GE, this->processDataNum);
    AscendC::Duplicate(tmp1Local, static_cast<float>(hi), this->processDataNum);
    AscendC::Compare(mask3Local, tmp0Local, tmp1Local, CMPMODE::LE, this->processDataNum);
    AscendC::Select(tmp0Local, mask3Local, tmp0Local, (float)hi, SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
    AscendC::Select(tmp0Local, mask2Local, tmp0Local, (float)eps, SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
    AscendC::Select(tmp0Local, mask1Local, tmp0Local, (float)nanValue, SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
    AscendC::Muls(tmp1Local, tmp0Local, float(-1.0), this->processDataNum);
    AscendC::Adds(tmp1Local, tmp1Local, float(1.0), this->processDataNum);
    AscendC::Div(tmp0Local, tmp0Local, tmp1Local, this->processDataNum);
    AscendC::Ln(tmp1Local, tmp0Local, this->processDataNum);
    AscendC::Cast(tmp2Local, tmp1Local, AscendC::RoundMode::CAST_NONE, this->processDataNum);
    AscendC::Cast(outLocal, tmp2Local, AscendC::RoundMode::CAST_TRUNC, this->processDataNum);
    outQueueY.EnQue<int8_t>(outLocal);
    inQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void KernelLogit<T>::ComputeInt16(int32_t progress) {
    AscendC::LocalTensor<int16_t> xLocal = inQueueX.DeQue<int16_t>();
    AscendC::LocalTensor<int16_t> outLocal = outQueueY.AllocTensor<int16_t>();
    AscendC::LocalTensor<float> tmp0Local = tmpQueue0.AllocTensor<float>();
    AscendC::LocalTensor<float> tmp1Local = tmpQueue1.AllocTensor<float>();
    
    AscendC::LocalTensor<uint8_t> mask1Local = tmpQueueMask1.AllocTensor<uint8_t>();
    AscendC::LocalTensor<uint8_t> mask2Local = tmpQueueMask2.AllocTensor<uint8_t>();
    AscendC::LocalTensor<uint8_t> mask3Local = tmpQueueMask3.AllocTensor<uint8_t>();

    AscendC::Cast(tmp0Local, xLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
    float nanValue = sqrt(static_cast<float>(-1.0));

    AscendC::Compare(mask1Local, tmp0Local, tmp0Local, CMPMODE::EQ, this->processDataNum);
    AscendC::Duplicate(tmp1Local, static_cast<float>(eps), this->processDataNum);
    AscendC::Compare(mask2Local, tmp0Local, tmp1Local, CMPMODE::GE, this->processDataNum);
    AscendC::Duplicate(tmp1Local, static_cast<float>(hi), this->processDataNum);    
    AscendC::Compare(mask3Local, tmp0Local, tmp1Local, CMPMODE::LE, this->processDataNum);
    AscendC::Select(tmp0Local, mask3Local, tmp0Local, (float)hi, SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
    AscendC::Select(tmp0Local, mask2Local, tmp0Local, (float)eps, SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
    AscendC::Select(tmp0Local, mask1Local, tmp0Local, (float)nanValue, SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
    AscendC::Muls(tmp1Local, tmp0Local, float(-1.0), this->processDataNum);    
    AscendC::Adds(tmp1Local, tmp1Local, float(1.0), this->processDataNum); 
    AscendC::Div(tmp0Local, tmp0Local, tmp1Local, this->processDataNum);
    AscendC::Ln(tmp1Local, tmp0Local, this->processDataNum);
    AscendC::Cast(outLocal, tmp1Local, AscendC::RoundMode::CAST_TRUNC, this->processDataNum);

    outQueueY.EnQue<int16_t>(outLocal);
    inQueueX.FreeTensor(xLocal); 
}
*/
template <typename T>
__aicore__ inline void KernelLogit<T>::Process()
{
    int32_t loopCount = this->tileNum;
    this->processDataNum = this->tileDataNum;
    for (int32_t i = 0; i < loopCount - 1; i++) {
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
    this->processDataNum = this->tailDataNum;
    CopyIn(loopCount - 1);
    Compute(loopCount - 1);
    CopyOut(loopCount - 1);
}

} // namespace NsLogit

#endif