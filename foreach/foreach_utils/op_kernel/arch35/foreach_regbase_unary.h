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
 * \file foreach_regbase_unary.h
 * \brief
 */
#ifndef FOREACH_REGBASE_UNARY_H
#define FOREACH_REGBASE_UNARY_H

#include "foreach_regbase_common.h"

#include <type_traits>

using namespace AscendC;

// Compute predicates opt in to the scalar-list batch transport with
// `static constexpr bool kScalarBatchEnabled = true;`.
template <typename Policy, typename = void>
struct HasScalarBatch : std::false_type {};
template <typename Policy>
struct HasScalarBatch<Policy, std::void_t<decltype(Policy::kScalarBatchEnabled)>>
    : std::integral_constant<bool, Policy::kScalarBatchEnabled> {};

template <typename T, typename Tiling, typename Predicate>
class ForeachRegbaseUnary {
public:
    __aicore__ inline ForeachRegbaseUnary(Predicate& p) : pred(p){};
    __aicore__ inline void Init(GM_ADDR inputs, GM_ADDR outputs, GM_ADDR workspace, const Tiling* tilingData,
                                TPipe* tPipe)
    {
        blockIdx = GetBlockIdx();
        inDesc = ListTensorDesc((__gm__ void*)inputs);
        outDesc = ListTensorDesc((__gm__ void*)outputs);
        ParseTilingData(tilingData);
        tPipe->InitBuffer(inQueue, BUFFER_NUM, inputsTensorUbSize * sizeof(T));
        tPipe->InitBuffer(outQueue, BUFFER_NUM, inputsTensorUbSize * sizeof(T));
        maxDataCount = inputsTensorUbSize;
    }

    __aicore__ inline void Process()
    {
        if (TryProcessScalarBatch()) {
            return;
        }
        for (uint16_t i = tensorStart; i <= tensorEnd; i++) {
            int64_t cursorStart = 0;
            int64_t cursorEnd = tensorDataCountList[i] - 1;
            int64_t dataCount = 0;
            if (i == tensorStart) {
                cursorStart = tensorStartOffset;
            }
            if (i == tensorEnd) {
                cursorEnd = tensorEndOffset;
            }
            dataCount = cursorEnd - cursorStart + 1;
            inTensorGM.SetGlobalBuffer(GetInputTensorAddr(i) + cursorStart);
            outTensorGM.SetGlobalBuffer(GetOutputTensorAddr(i) + cursorStart);
            SingleTensorProcess(dataCount);
        }
    }

    template <typename T1, typename T2>
    __aicore__ inline T1 CEIL_DIV(T1 a, T2 b)
    {
        return (a + b - 1) / b;
    };

    __aicore__ inline void ParseTilingData(const Tiling* tilingData)
    {
        inputsTensorUbSize = tilingData->inputsTensorUbSize;
        tensorDataCountList = (int64_t*)tilingData->tensorDataCountList;
        tensorStart = tilingData->tensorStartList[blockIdx];
        tensorEnd = tilingData->tensorEndList[blockIdx];
        tensorStartOffset = tilingData->tensorStartOffsetList[blockIdx];
        tensorEndOffset = tilingData->tensorEndOffsetList[blockIdx];
    }
    __aicore__ inline void SingleTensorProcess(int64_t dataCount)
    {
        // Batch handling and calculation.
        int64_t quotient = CEIL_DIV(dataCount, maxDataCount);
        for (int64_t i = 0; i < quotient; i++) {
            int64_t currentDataCount = (i == (quotient - 1)) ? (dataCount - (quotient - 1) * maxDataCount) :
                                                               maxDataCount;
            CopyIn(i, currentDataCount);
            Compute(currentDataCount);
            CopyOut(i, currentDataCount);
        }
    }

    // Scalar-list fast path (mirrors the flat-framework TryProcessScalarBatch): when this core
    // owns a run of >=8 single-element tensors with no partial offsets, copy each scalar into a
    // 32B-aligned slot of one UB tile, run a single vector body over the whole slot range and
    // scatter the first element of each slot back.  Chunking bounds the outstanding MTE2
    // descriptors; the per-tensor EnQue/DeQue and vector-op fixed cost is paid once per chunk
    // instead of once per tensor.
    __aicore__ inline bool TryProcessScalarBatch()
    {
        if constexpr (!HasScalarBatch<Predicate>::value) {
            return false;
        }
        constexpr uint32_t SLOT_BYTES = 32U;
        constexpr uint32_t SLOT_ELEMS = (SLOT_BYTES / sizeof(T)) == 0U ? 1U : (SLOT_BYTES / sizeof(T));
        constexpr uint32_t MIN_BATCH = 8U;
        constexpr uint32_t MAX_BATCH = 8U;
        if (tensorStartOffset != 0 || tensorEndOffset != 0) {
            return false;
        }
        uint32_t n = static_cast<uint32_t>(tensorEnd - tensorStart + 1);
        if (n < MIN_BATCH || static_cast<uint64_t>(n) * SLOT_ELEMS > maxDataCount) {
            return false;
        }
        for (uint32_t i = 0; i < n; ++i) {
            if (tensorDataCountList[tensorStart + i] != 1) {
                return false;
            }
        }

        DataCopyPadExtParams<T> padParams;
        padParams.isPad = true;
        padParams.leftPadding = 0;
        padParams.rightPadding = static_cast<uint8_t>(SLOT_ELEMS - 1U);
        padParams.paddingValue = static_cast<T>(0);
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = sizeof(T);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;

        for (uint32_t base = 0; base < n; base += MAX_BATCH) {
            uint32_t m = (n - base < MAX_BATCH) ? (n - base) : MAX_BATCH;
            LocalTensor<T> inputLocal = inQueue.template AllocTensor<T>();
            for (uint32_t i = 0; i < m; ++i) {
                GlobalTensor<T> src;
                src.SetGlobalBuffer(inDesc.GetDataPtr<__gm__ T>(tensorStart + base + i), 1);
#if __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202
                DataCopyPad(inputLocal[i * SLOT_ELEMS], src, copyParams, padParams, true);
#else
                DataCopyPad(inputLocal[i * SLOT_ELEMS], src, copyParams, padParams);
#endif
            }
            inQueue.EnQue(inputLocal);
            inputLocal = inQueue.template DeQue<T>();
            LocalTensor<T> outputLocal = outQueue.template AllocTensor<T>();
            pred.Compute(inputLocal, outputLocal, static_cast<int64_t>(m * SLOT_ELEMS));
            inQueue.FreeTensor(inputLocal);
            outQueue.template EnQue<T>(outputLocal);
            outputLocal = outQueue.template DeQue<T>();
            for (uint32_t i = 0; i < m; ++i) {
                GlobalTensor<T> dst;
                dst.SetGlobalBuffer(outDesc.GetDataPtr<__gm__ T>(tensorStart + base + i), 1);
                DataCopyPad(dst, outputLocal[i * SLOT_ELEMS], copyParams);
            }
            outQueue.FreeTensor(outputLocal);
        }
        return true;
    }

    __aicore__ inline void CopyIn(int64_t index, int64_t dataCount)
    {
        LocalTensor<T> dataLocal = inQueue.AllocTensor<T>();
        DataCopyPadExtParams<T> dataCopyPadExtParams;
        dataCopyPadExtParams.isPad = false;
        dataCopyPadExtParams.leftPadding = 0;
        dataCopyPadExtParams.rightPadding = 0;
        dataCopyPadExtParams.paddingValue = 0;
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = dataCount * sizeof(T);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
#if __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202
        DataCopyPad(dataLocal, inTensorGM[1ULL * index * maxDataCount], copyInParams, dataCopyPadExtParams, true);
#else
        DataCopyPad(dataLocal, inTensorGM[1ULL * index * maxDataCount], copyInParams, dataCopyPadExtParams);
#endif
        inQueue.EnQue(dataLocal);
    }

    __aicore__ inline void Compute(int64_t dataCount)
    {
        LocalTensor<T> inLocal = inQueue.template DeQue<T>();
        LocalTensor<T> outLocal = outQueue.template AllocTensor<T>();
        pred.Compute(inLocal, outLocal, dataCount);
        inQueue.FreeTensor(inLocal);
        outQueue.template EnQue<T>(outLocal);
    }

    __aicore__ inline void CopyOut(int64_t index, int64_t dataCount)
    {
        LocalTensor<T> retLocal = outQueue.DeQue<T>();
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = dataCount * sizeof(T);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad(outTensorGM[1ULL * index * maxDataCount], retLocal, copyInParams);
        outQueue.FreeTensor(retLocal);
    }

    __aicore__ inline __gm__ T* GetInputTensorAddr(uint16_t index)
    {
        return (__gm__ T*)inDesc.GetDataPtr<__gm__ T>(index);
    }

    __aicore__ inline __gm__ T* GetOutputTensorAddr(uint16_t index)
    {
        return (__gm__ T*)outDesc.GetDataPtr<__gm__ T>(index);
    }

protected:
    static constexpr int32_t BUFFER_NUM = 2;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;

    GlobalTensor<T> inTensorGM;
    GlobalTensor<T> outTensorGM;

    int64_t blockIdx = 0;

    uint32_t maxDataCount = {0};
    // tiling params
    uint64_t inputsTensorUbSize = 0;
    int64_t* tensorDataCountList = nullptr;
    uint16_t tensorStart = {0};
    uint16_t tensorEnd = {0};
    int64_t tensorStartOffset = {0};
    int64_t tensorEndOffset = {0};

    ListTensorDesc inDesc;
    ListTensorDesc outDesc;

private:
    Predicate& pred;
};

#endif // FOREACH_REGBASE_UNARY_H
