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
 * \file masked_fill_range.h
 * \brief Kernel implementation for MaskedFillRange operator
 */
#ifndef MASKED_FILL_RANGE_H
#define MASKED_FILL_RANGE_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

namespace NsMaskedFillRange {
using namespace AscendC;

constexpr uint32_t ALIGNED_32B = 32;

template <typename T>
class MaskedFillRange {
public:
    __aicore__ inline MaskedFillRange() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR start, GM_ADDR end, GM_ADDR value,
                                GM_ADDR y, const MaskedFillRangeTilingData* tilingData,
                                TPipe* tPipe)
    {
        this->coreNum = tilingData->coreNum;
        this->batchSize = tilingData->batchSize;
        this->dimSize = tilingData->dimSize;
        this->numRanges = tilingData->numRanges;
        this->dtypeSize = tilingData->dtypeSize;
        this->ubSizeBytes = tilingData->ubSize;
        this->pipe = tPipe;

        // Compute core batch assignment
        uint64_t frontCoreNum = tilingData->frontCoreNum;
        uint64_t frontCoreBatch = tilingData->frontCoreBatch;
        uint64_t tailCoreBatch = tilingData->tailCoreBatch;

        uint32_t blockIdx = GetBlockIdx();
        if (blockIdx < frontCoreNum) {
            this->coreBatchStart = blockIdx * frontCoreBatch;
            this->coreBatchCount = frontCoreBatch;
        } else {
            this->coreBatchStart = frontCoreNum * frontCoreBatch +
                                   (blockIdx - frontCoreNum) * tailCoreBatch;
            this->coreBatchCount = tailCoreBatch;
        }

        // Set up GM tensors
        this->xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
        this->startGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(start));
        this->endGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(end));
        this->valueGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(value));
        this->yGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));

        // Init UB buffer - use full UB
        this->pipe->InitBuffer(this->ubBuf, this->ubSizeBytes);
    }

    __aicore__ inline void Process()
    {
        for (uint64_t n = coreBatchStart; n < coreBatchStart + coreBatchCount; n++) {
            CopyXRow(n);
            FillRanges(n);
        }
    }

private:
    __aicore__ inline void PipeMte2S()
    {
        event_t id = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(id);
        WaitFlag<HardEvent::MTE2_S>(id);
    }

    __aicore__ inline void PipeMte3S()
    {
        event_t id = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
        SetFlag<HardEvent::MTE3_S>(id);
        WaitFlag<HardEvent::MTE3_S>(id);
    }

    __aicore__ inline void PipeVS()
    {
        event_t id = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(id);
        WaitFlag<HardEvent::V_S>(id);
    }

    __aicore__ inline void CopyXRow(uint64_t n)
    {
        uint64_t rowElems = dimSize;
        uint64_t gmElemOffset = n * dimSize;

        // Calculate UB capacity for copy (use full UB)
        uint64_t ubCapElems = ubSizeBytes / sizeof(T);

        uint64_t copied = 0;
        while (copied < rowElems) {
            uint64_t curElems = rowElems - copied;
            if (curElems > ubCapElems) {
                curElems = ubCapElems;
            }

            auto ubLocal = ubBuf.template Get<T>();
            uint32_t copyBytes = static_cast<uint32_t>(curElems * sizeof(T));
            DataCopyExtParams copyInParams{1, copyBytes, 0, 0, 0};
            DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
            DataCopyPad(ubLocal, xGm[gmElemOffset + copied], copyInParams, padParams);
            PipeMte2S();

            DataCopyExtParams copyOutParams{1, copyBytes, 0, 0, 0};
            DataCopyPad(yGm[gmElemOffset + copied], ubLocal, copyOutParams);
            PipeMte3S();

            copied += curElems;
        }
    }

    __aicore__ inline void FillRanges(uint64_t n)
    {
        for (uint64_t i = 0; i < numRanges; i++) {
            // Load start[i, n] and end[i, n]
            // start shape is (num, N), so element at [i, n] = i * batchSize + n
            int32_t s = LoadInt32FromGm(startGm, i * batchSize + n);
            int32_t e = LoadInt32FromGm(endGm, i * batchSize + n);

            // Boundary clipping
            if (s < 0) s = 0;
            if (e > static_cast<int32_t>(dimSize)) e = static_cast<int32_t>(dimSize);
            if (s >= e) continue;

            // Load value[i]
            T val = LoadValueFromGm(i);

            // Fill output[n, s:e] with val
            uint64_t fillLen = static_cast<uint64_t>(e - s);
            uint64_t gmFillOffset = n * dimSize + static_cast<uint64_t>(s);
            FillAndCopyOut(gmFillOffset, val, fillLen);
        }
    }

    __aicore__ inline int32_t LoadInt32FromGm(GlobalTensor<int32_t> gm, uint64_t idx)
    {
        auto ubLocal = ubBuf.template Get<int32_t>();
        DataCopyExtParams params{1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
        DataCopyPadExtParams<int32_t> padParams{false, 0, 0, 0};
        DataCopyPad(ubLocal, gm[idx], params, padParams);
        PipeMte2S();
        return ubLocal.GetValue(0);
    }

    __aicore__ inline T LoadValueFromGm(uint64_t idx)
    {
        auto ubLocal = ubBuf.template Get<T>();
        DataCopyExtParams params{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(ubLocal, valueGm[idx], params, padParams);
        PipeMte2S();
        return ubLocal.GetValue(0);
    }

    __aicore__ inline void FillAndCopyOut(uint64_t gmOffset, T val, uint64_t count)
    {
        auto ubLocal = ubBuf.template Get<T>();
        uint64_t ubCapElems = ubSizeBytes / sizeof(T);

        uint64_t filled = 0;
        while (filled < count) {
            uint64_t curElems = count - filled;
            if (curElems > ubCapElems) {
                curElems = ubCapElems;
            }

            // Duplicate requires element count aligned to dtype-specific minimum
            // float32: 8, float16/bf16: 16, int8: 32, int32: 8
            uint64_t alignElems = ALIGNED_32B / sizeof(T);
            if (alignElems == 0) alignElems = 1;
            uint64_t dupElems = ((curElems + alignElems - 1) / alignElems) * alignElems;
            if (dupElems > ubCapElems) dupElems = ubCapElems;

            Duplicate(ubLocal, val, static_cast<int32_t>(dupElems));
            PipeVS();

            uint32_t copyBytes = static_cast<uint32_t>(curElems * sizeof(T));
            DataCopyExtParams copyParams{1, copyBytes, 0, 0, 0};
            DataCopyPad(yGm[gmOffset + filled], ubLocal, copyParams);
            PipeMte3S();

            filled += curElems;
        }
    }

    TPipe* pipe = nullptr;
    TBuf<TPosition::VECCALC> ubBuf;

    GlobalTensor<T> xGm;
    GlobalTensor<int32_t> startGm;
    GlobalTensor<int32_t> endGm;
    GlobalTensor<T> valueGm;
    GlobalTensor<T> yGm;

    uint32_t coreNum = 0;
    uint64_t batchSize = 0;
    uint64_t dimSize = 0;
    uint64_t numRanges = 0;
    uint64_t dtypeSize = 0;
    uint64_t ubSizeBytes = 0;
    uint64_t coreBatchStart = 0;
    uint64_t coreBatchCount = 0;
};

}  // namespace NsMaskedFillRange

#endif
