/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INPLACE_INDEX_ADD_WITH_SORTED_FP32_FIXED_H
#define INPLACE_INDEX_ADD_WITH_SORTED_FP32_FIXED_H

#include "kernel_operator.h"

template <typename IndexT, int32_t InputRows, int32_t Groups, int32_t ChannelParts = 1>
class InplaceIndexAddWithSortedFp32Fixed {
public:
    __aicore__ inline void Run(
        GM_ADDR var, GM_ADDR value, GM_ADDR sortedIndices, GM_ADDR pos, GM_ADDR alpha, bool hasAlpha)
    {
        using namespace AscendC;
        const int32_t block = GetBlockIdx();
        if (block >= Groups * ChannelParts) {
            return;
        }
        const int32_t group = block % Groups;

        GlobalTensor<IndexT> indicesGm, positionsGm;
        indicesGm.SetGlobalBuffer(reinterpret_cast<__gm__ IndexT*>(sortedIndices), InputRows);
        positionsGm.SetGlobalBuffer(reinterpret_cast<__gm__ IndexT*>(pos), InputRows);
        TPipe pipe;
        TBuf<QuePosition::VECCALC> metadataBuffer, accumulatorBuffer;
        TQue<QuePosition::VECIN, 1> rowQueue;
        pipe.InitBuffer(metadataBuffer, 2 * InputRows * sizeof(IndexT));
        pipe.InitBuffer(accumulatorBuffer, WIDTH * sizeof(float));
        pipe.InitBuffer(rowQueue, 1, WIDTH * sizeof(float));

        auto metadata = metadataBuffer.Get<IndexT>();
        DataCopy(metadata, indicesGm, InputRows);
        DataCopy(metadata[InputRows], positionsGm, InputRows);
        auto metadataReady = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(metadataReady);
        WaitFlag<HardEvent::MTE2_S>(metadataReady);

        const int32_t begin = LowerBound(metadata, group);
        const int32_t end = LowerBound(metadata, group + 1);
        if (begin == end) {
            return;
        }
        const bool longGroup = end - begin > InputRows / Groups;
        if constexpr (ChannelParts > 1) {
            if (block >= Groups && !longGroup) {
                return;
            }
        }
        float scale = 1.0f;
        if (hasAlpha) {
            GlobalTensor<float> alphaGm;
            alphaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alpha), 1);
            scale = alphaGm.GetValue(0);
        }
        GlobalTensor<float> varGm, valueGm;
        varGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(var), Groups * WIDTH);
        valueGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(value), InputRows * WIDTH);

        auto accumulator = accumulatorBuffer.Get<float>();
        if constexpr (ChannelParts > 1) {
            if (longGroup) {
                AccumulateLongGroup(pipe, accumulator, varGm, valueGm,
                                    metadata, group, block / Groups, begin, end, scale);
                return;
            }
        }
        const int32_t destinationOffset = group * WIDTH;
        DataCopy(accumulator, varGm[destinationOffset], WIDTH);
        for (int32_t i = begin; i < end; ++i) {
            const int64_t sourceOffset = static_cast<int64_t>(metadata.GetValue(InputRows + i)) * WIDTH;
            auto row = rowQueue.AllocTensor<float>();
            DataCopy(row, valueGm[sourceOffset], WIDTH);
            rowQueue.EnQue(row);
            row = rowQueue.DeQue<float>();
            // The queue wait also covers the earlier accumulator read on MTE2.
            if (scale != 1.0f) {
                Muls(row, row, scale, WIDTH);
                PipeBarrier<PIPE_V>();
            }
            Add(accumulator, accumulator, row, WIDTH);
            PipeBarrier<PIPE_V>();
            rowQueue.FreeTensor(row);
        }
        auto resultReady = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(resultReady);
        WaitFlag<HardEvent::V_MTE3>(resultReady);
        DataCopy(varGm[destinationOffset], accumulator, WIDTH);
    }

private:
    static constexpr int32_t WIDTH = 768;
    static_assert(WIDTH % ChannelParts == 0 && (WIDTH / ChannelParts) * sizeof(float) % 32 == 0,
                  "Channel partitions must be aligned to the data-copy block size");

    __aicore__ inline void AccumulateLongGroup(AscendC::TPipe& pipe, AscendC::LocalTensor<float>& accumulator,
        AscendC::GlobalTensor<float>& varGm, AscendC::GlobalTensor<float>& valueGm,
        const AscendC::LocalTensor<IndexT>& metadata, int32_t group, int32_t part,
        int32_t begin, int32_t end, float scale)
    {
        using namespace AscendC;
        constexpr int32_t channels = WIDTH / ChannelParts;
        constexpr int32_t dataCopyBlock = 32;
        constexpr uint16_t rowBlocks = channels * sizeof(float) / dataCopyBlock;
        constexpr uint16_t sourceGap = (WIDTH - channels) * sizeof(float) / dataCopyBlock;
        const int32_t channelStart = part * channels;
        const int32_t destinationOffset = group * WIDTH + channelStart;
        TBuf<QuePosition::VECCALC> groupBuffer;
        pipe.InitBuffer(groupBuffer, InputRows * channels * sizeof(float));
        auto rows = groupBuffer.Get<float>();

        DataCopy(accumulator, varGm[destinationOffset], channels);
        // Coalesce consecutive source positions without reordering their FP32 additions.
        for (int32_t i = begin; i < end;) {
            const int64_t sourceRow = static_cast<int64_t>(metadata.GetValue(InputRows + i));
            int32_t next = i + 1;
            while (next < end && metadata.GetValue(InputRows + next) == sourceRow + next - i) {
                ++next;
            }
            const DataCopyParams copyParams{static_cast<uint16_t>(next - i), rowBlocks, sourceGap, 0};
            DataCopy(rows[(i - begin) * channels], valueGm[sourceRow * WIDTH + channelStart], copyParams);
            i = next;
        }
        auto rowsReady = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(rowsReady);
        WaitFlag<HardEvent::MTE2_V>(rowsReady);

        for (int32_t i = 0; i < end - begin; ++i) {
            auto row = rows[i * channels];
            if (scale != 1.0f) {
                Muls(row, row, scale, channels);
                PipeBarrier<PIPE_V>();
            }
            Add(accumulator, accumulator, row, channels);
            PipeBarrier<PIPE_V>();
        }
        auto rowsDone = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(rowsDone);
        WaitFlag<HardEvent::V_MTE3>(rowsDone);
        DataCopy(varGm[destinationOffset], accumulator, channels);
    }

    __aicore__ inline int32_t LowerBound(const AscendC::LocalTensor<IndexT>& indices, int32_t group)
    {
        int32_t first = 0;
        int32_t last = InputRows;
        while (first < last) {
            const int32_t middle = first + (last - first) / 2;
            if (indices.GetValue(middle) < group) {
                first = middle + 1;
            } else {
                last = middle;
            }
        }
        return first;
    }
};
#endif
