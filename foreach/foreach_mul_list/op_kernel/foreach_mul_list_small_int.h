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
 * \file foreach_mul_list_small_int.h
 * \brief
 */
#ifndef FOREACH_MUL_LIST_SMALL_INT_H
#define FOREACH_MUL_LIST_SMALL_INT_H

#include "kernel_operator.h"

namespace ForeachMulList {
using namespace AscendC;

constexpr int32_t SMALL_INT_BUFFER_NUM = 1;
constexpr uint8_t SMALL_INT_CAST_BUFFER_MULTIPLE = 2;

template <typename T, typename P>
class ForeachMulListSmallInt {
public:
    __aicore__ inline ForeachMulListSmallInt(){};
    __aicore__ inline void Init(
        GM_ADDR inputs1, GM_ADDR inputs2, GM_ADDR outputs, GM_ADDR workspace, const ForeachCommonTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ParseTilingData(const ForeachCommonTilingData* tilingData);
    __aicore__ inline void SingleTensorProcess(int64_t dataCount);
    __aicore__ inline void CopyIn(uint32_t index, int64_t dataCount, bool isRemainder);
    __aicore__ inline void Compute(uint32_t index, int64_t dataCount, bool isRemainder);
    __aicore__ inline void ComputeInt8(const LocalTensor<T>& inputLocal1, const LocalTensor<T>& inputLocal2,
        const LocalTensor<T>& outputLocal, int64_t dataCount);
    __aicore__ inline void ComputeUint8(const LocalTensor<T>& inputLocal1, const LocalTensor<T>& inputLocal2,
        const LocalTensor<T>& outputLocal, int64_t dataCount);
    __aicore__ inline __gm__ T* GetTensorAddr(uint16_t index, GM_ADDR tensorPtr);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, SMALL_INT_BUFFER_NUM> inputQueue1;
    TQue<QuePosition::VECIN, SMALL_INT_BUFFER_NUM> inputQueue2;
    TQue<QuePosition::VECOUT, SMALL_INT_BUFFER_NUM> outputQueue;
    TBuf<QuePosition::VECCALC> castBuf;

    GlobalTensor<T> inputGm1;
    GlobalTensor<T> inputGm2;
    GlobalTensor<T> outputGm;

    GM_ADDR inputPtr1 = nullptr;
    GM_ADDR inputPtr2 = nullptr;
    GM_ADDR outputPtr = nullptr;

    int64_t blockIdx = 0;
    uint32_t maxDataCount = 0;
    uint32_t maxCastDataCount = 0;

    uint64_t inputsTensorUbSize = 0;
    const int64_t* tensorDataCountList = nullptr;
    uint16_t tensorStart = 0;
    uint16_t tensorEnd = 0;
    int64_t tensorStartOffset = 0;
    int64_t tensorEndOffset = 0;
};

template <typename T, typename P>
__aicore__ inline void ForeachMulListSmallInt<T, P>::Init(
    GM_ADDR inputs1, GM_ADDR inputs2, GM_ADDR outputs, GM_ADDR workspace, const ForeachCommonTilingData* tilingData)
{
    blockIdx = GetBlockIdx();
    inputPtr1 = inputs1;
    inputPtr2 = inputs2;
    outputPtr = outputs;
    ParseTilingData(tilingData);

    pipe.InitBuffer(inputQueue1, SMALL_INT_BUFFER_NUM, inputsTensorUbSize);
    pipe.InitBuffer(inputQueue2, SMALL_INT_BUFFER_NUM, inputsTensorUbSize);
    pipe.InitBuffer(outputQueue, SMALL_INT_BUFFER_NUM, inputsTensorUbSize);
    pipe.InitBuffer(castBuf, inputsTensorUbSize * SMALL_INT_CAST_BUFFER_MULTIPLE);

    maxDataCount = inputsTensorUbSize / sizeof(P);
    maxCastDataCount = maxDataCount;
}

template <typename T, typename P>
__aicore__ inline void ForeachMulListSmallInt<T, P>::Process()
{
    for (uint16_t i = tensorStart; i <= tensorEnd; i++) {
        int64_t cursorStart = 0;
        int64_t cursorEnd = tensorDataCountList[i] - 1;
        if (i == tensorStart) {
            cursorStart = tensorStartOffset;
        }
        if (i == tensorEnd) {
            cursorEnd = tensorEndOffset;
        }

        int64_t dataCount = cursorEnd - cursorStart + 1;
        inputGm1.SetGlobalBuffer(GetTensorAddr(i, inputPtr1) + cursorStart);
        inputGm2.SetGlobalBuffer(GetTensorAddr(i, inputPtr2) + cursorStart);
        outputGm.SetGlobalBuffer(GetTensorAddr(i, outputPtr) + cursorStart);
        SingleTensorProcess(dataCount);
    }
}

template <typename T, typename P>
__aicore__ inline void ForeachMulListSmallInt<T, P>::ParseTilingData(const ForeachCommonTilingData* tilingData)
{
    inputsTensorUbSize = tilingData->inputsTensorUbSize;
    tensorDataCountList = tilingData->tensorDataCountList;
    tensorStart = tilingData->tensorStartList[blockIdx];
    tensorEnd = tilingData->tensorEndList[blockIdx];
    tensorStartOffset = tilingData->tensorStartOffsetList[blockIdx];
    tensorEndOffset = tilingData->tensorEndOffsetList[blockIdx];
}

template <typename T, typename P>
__aicore__ inline void ForeachMulListSmallInt<T, P>::SingleTensorProcess(int64_t dataCount)
{
    uint32_t copyTimes = dataCount / maxDataCount;
    uint32_t copyTimesRemainder = dataCount % maxDataCount;
    uint32_t tempDataCount = maxDataCount;

    if (copyTimesRemainder > 0) {
        copyTimes++;
    }

    for (uint32_t i = 0; i < copyTimes; i++) {
        bool isRemainder = false;
        if (i == copyTimes - 1 && copyTimesRemainder > 0) {
            isRemainder = true;
            tempDataCount = copyTimesRemainder;
        }
        CopyIn(i, tempDataCount, isRemainder);
        Compute(i, tempDataCount, isRemainder);
    }
}

template <typename T, typename P>
__aicore__ inline void ForeachMulListSmallInt<T, P>::CopyIn(uint32_t index, int64_t dataCount, bool isRemainder)
{
    LocalTensor<T> inputLocal1 = inputQueue1.template AllocTensor<T>();
    LocalTensor<T> inputLocal2 = inputQueue2.template AllocTensor<T>();
    if (isRemainder) {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(dataCount * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(inputLocal1, inputGm1[1ULL * index * maxDataCount], copyParams, padParams);
        DataCopyPad(inputLocal2, inputGm2[1ULL * index * maxDataCount], copyParams, padParams);
    } else {
        DataCopy(inputLocal1, inputGm1[1ULL * index * maxDataCount], dataCount);
        DataCopy(inputLocal2, inputGm2[1ULL * index * maxDataCount], dataCount);
    }
    inputQueue1.EnQue(inputLocal1);
    inputQueue2.EnQue(inputLocal2);
}

template <typename T, typename P>
__aicore__ inline void ForeachMulListSmallInt<T, P>::Compute(uint32_t index, int64_t dataCount, bool isRemainder)
{
    LocalTensor<T> inputLocal1 = inputQueue1.template DeQue<T>();
    LocalTensor<T> inputLocal2 = inputQueue2.template DeQue<T>();
    LocalTensor<T> outputLocal = outputQueue.template AllocTensor<T>();
    LocalTensor<P> castTensor = castBuf.Get<P>();

    if constexpr (IsSameType<T, int8_t>::value) {
        ComputeInt8(inputLocal1, inputLocal2, outputLocal, dataCount);
    } else if constexpr (IsSameType<T, uint8_t>::value) {
        ComputeUint8(inputLocal1, inputLocal2, outputLocal, dataCount);
    } else {
        PipeBarrier<PIPE_V>();
        Cast(castTensor, inputLocal1, RoundMode::CAST_NONE, dataCount);
        PipeBarrier<PIPE_V>();
        Cast(castTensor[maxCastDataCount], inputLocal2, RoundMode::CAST_NONE, dataCount);
        PipeBarrier<PIPE_V>();
        Mul(castTensor, castTensor, castTensor[maxCastDataCount], dataCount);
        PipeBarrier<PIPE_V>();
        Cast(outputLocal, castTensor, RoundMode::CAST_RINT, dataCount);
        PipeBarrier<PIPE_V>();
    }

    inputQueue1.FreeTensor(inputLocal1);
    inputQueue2.FreeTensor(inputLocal2);
    outputQueue.template EnQue<T>(outputLocal);

    LocalTensor<T> retLocal = outputQueue.template DeQue<T>();
    if (isRemainder) {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(dataCount * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGm[1ULL * index * maxDataCount], retLocal, copyParams);
    } else {
        DataCopy(outputGm[1ULL * index * maxDataCount], retLocal, dataCount);
    }
    outputQueue.FreeTensor(retLocal);
}

template <typename T, typename P>
__aicore__ inline void ForeachMulListSmallInt<T, P>::ComputeInt8(const LocalTensor<T>& inputLocal1,
    const LocalTensor<T>& inputLocal2, const LocalTensor<T>& outputLocal, int64_t dataCount)
{
    __local_mem__ int8_t* inputAddr1 = (__local_mem__ int8_t*)inputLocal1.GetPhyAddr();
    __local_mem__ int8_t* inputAddr2 = (__local_mem__ int8_t*)inputLocal2.GetPhyAddr();
    __local_mem__ int8_t* outputAddr = (__local_mem__ int8_t*)outputLocal.GetPhyAddr();

    constexpr uint32_t vfLen = AscendC::VECTOR_REG_WIDTH / sizeof(int16_t);
    uint16_t loopTimes = static_cast<uint16_t>((static_cast<uint32_t>(dataCount) + vfLen - 1) / vfLen);
    uint32_t maskLen = static_cast<uint32_t>(dataCount);
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<int16_t> inputReg1;
        AscendC::MicroAPI::RegTensor<int16_t> inputReg2;
        AscendC::MicroAPI::RegTensor<int16_t> outputReg;
        AscendC::MicroAPI::MaskReg maskReg;
        for (uint16_t i = 0; i < loopTimes; ++i) {
            uint32_t offset = i * vfLen;
            maskReg = AscendC::MicroAPI::UpdateMask<int16_t>(maskLen);
            AscendC::MicroAPI::DataCopy<int8_t, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B8>(
                (AscendC::MicroAPI::RegTensor<int8_t>&)inputReg1, inputAddr1 + offset);
            AscendC::MicroAPI::DataCopy<int8_t, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B8>(
                (AscendC::MicroAPI::RegTensor<int8_t>&)inputReg2, inputAddr2 + offset);
            AscendC::MicroAPI::Mul(outputReg, inputReg1, inputReg2, maskReg);
            AscendC::MicroAPI::DataCopy<int8_t, AscendC::MicroAPI::StoreDist::DIST_PACK_B16>(
                outputAddr + offset, (AscendC::MicroAPI::RegTensor<int8_t>&)outputReg, maskReg);
            maskLen -= vfLen;
        }
    }
}

template <typename T, typename P>
__aicore__ inline void ForeachMulListSmallInt<T, P>::ComputeUint8(const LocalTensor<T>& inputLocal1,
    const LocalTensor<T>& inputLocal2, const LocalTensor<T>& outputLocal, int64_t dataCount)
{
    __local_mem__ uint8_t* inputAddr1 = (__local_mem__ uint8_t*)inputLocal1.GetPhyAddr();
    __local_mem__ uint8_t* inputAddr2 = (__local_mem__ uint8_t*)inputLocal2.GetPhyAddr();
    __local_mem__ uint8_t* outputAddr = (__local_mem__ uint8_t*)outputLocal.GetPhyAddr();

    constexpr uint32_t vfLen = AscendC::VECTOR_REG_WIDTH / sizeof(uint16_t);
    uint16_t loopTimes = static_cast<uint16_t>((static_cast<uint32_t>(dataCount) + vfLen - 1) / vfLen);
    uint32_t maskLen = static_cast<uint32_t>(dataCount);
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<uint16_t> inputReg1;
        AscendC::MicroAPI::RegTensor<uint16_t> inputReg2;
        AscendC::MicroAPI::RegTensor<uint16_t> outputReg;
        AscendC::MicroAPI::MaskReg maskReg;
        for (uint16_t i = 0; i < loopTimes; ++i) {
            uint32_t offset = i * vfLen;
            maskReg = AscendC::MicroAPI::UpdateMask<uint16_t>(maskLen);
            AscendC::MicroAPI::DataCopy<uint8_t, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B8>(
                (AscendC::MicroAPI::RegTensor<uint8_t>&)inputReg1, inputAddr1 + offset);
            AscendC::MicroAPI::DataCopy<uint8_t, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B8>(
                (AscendC::MicroAPI::RegTensor<uint8_t>&)inputReg2, inputAddr2 + offset);
            AscendC::MicroAPI::Mul(outputReg, inputReg1, inputReg2, maskReg);
            AscendC::MicroAPI::DataCopy<uint8_t, AscendC::MicroAPI::StoreDist::DIST_PACK_B16>(
                outputAddr + offset, (AscendC::MicroAPI::RegTensor<uint8_t>&)outputReg, maskReg);
            maskLen -= vfLen;
        }
    }
}

template <typename T, typename P>
__aicore__ inline __gm__ T* ForeachMulListSmallInt<T, P>::GetTensorAddr(uint16_t index, GM_ADDR tensorPtr)
{
    __gm__ uint64_t* dataAddr = reinterpret_cast<__gm__ uint64_t*>(tensorPtr);
    uint64_t tensorPtrOffset = *dataAddr;
    __gm__ uint64_t* tensorPtrAddr = dataAddr + (tensorPtrOffset >> 3);
    return reinterpret_cast<__gm__ T*>(*(tensorPtrAddr + index));
}

} // namespace ForeachMulList

#endif // FOREACH_MUL_LIST_SMALL_INT_H
