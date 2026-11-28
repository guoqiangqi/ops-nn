/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SORTED_SEGMENT_SUM_SIMD_LOW_PRECISION_H
#define SORTED_SEGMENT_SUM_SIMD_LOW_PRECISION_H

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "sorted_segment_sum_tiling_data.h"

namespace SortedSegmentSum {
using namespace AscendC;

template <typename T, typename IndexT>
class LowPrecisionSegmentSum {
public:
    __aicore__ inline void Run(GM_ADDR var, GM_ADDR source, GM_ADDR ids, const SortedSegmentSumTilingData& data)
    {
        if (data.indicesCount == 0 || data.outputElements == 0) {
            return;
        }
        src_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(source));
        dst_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(var), data.outputElements);
        ids_.SetGlobalBuffer(reinterpret_cast<__gm__ IndexT*>(ids), data.indicesCount);

        const int32_t tile = data.lowPrecisionTile;
        const int32_t rowsPerCopy = tile == DMA_COLUMNS ? 128 : 64;
        const int32_t baseOffset = reinterpret_cast<uint64_t>(var) % DMA_BYTES / sizeof(T);
        TPipe pipe;
        const int32_t stateColumns = tile < LANES ? LANES : tile;
        // A masked accumulation still loads a full register at a row tail.
        pipe.InitBuffer(updates_, 2, (rowsPerCopy * tile + LANES) * sizeof(T));
        pipe.InitBuffer(output_, stateColumns * sizeof(T));
        pipe.InitBuffer(state_, stateColumns * sizeof(float));
        const auto output = output_.Get<T>();
        const auto state = state_.Get<float>();
        for (int64_t task = GetBlockIdx(); task < data.taskCount; task += data.usedCoreNum) {
            const int64_t start = task * tile - baseOffset;
            const int64_t end = Min(start + tile, data.outputElements);
            for (int64_t pos = start < 0 ? 0 : start; pos < end;) {
                const int64_t row = pos / data.innerSize;
                const int64_t col = pos % data.innerSize;
                const int32_t cols = static_cast<int32_t>(Min(end - pos, data.innerSize - col));
                const int64_t outer = row / data.varDimNum;
                const int32_t group = static_cast<int32_t>(row % data.varDimNum);
                const int32_t first = LowerBound(0, data.indicesCount, group);
                const int32_t last = LowerBound(first, data.indicesCount, group + 1);
                if (first != last) {
                    Process(pipe, output, state, pos, (outer * data.indicesCount + first) * data.innerSize + col,
                            data.innerSize, cols, last - first, rowsPerCopy);
                }
                pos += cols;
            }
        }
    }

private:
    static constexpr uint32_t DMA_BYTES = 32;
    static constexpr uint32_t DMA_COLUMNS = DMA_BYTES / sizeof(T);
    static constexpr uint32_t LANES = platform::GetVRegSize() / sizeof(float);
    static constexpr Reg::CastTrait TO_FLOAT = {
        Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait FROM_FLOAT = {
        Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

    static __aicore__ inline int64_t Min(int64_t a, int64_t b)
    {
        return a < b ? a : b;
    }

    template <HardEvent Event>
    static __aicore__ inline void Sync(TPipe& pipe)
    {
        const auto event = static_cast<event_t>(pipe.FetchEventID(Event));
        SetFlag<Event>(event);
        WaitFlag<Event>(event);
    }

    __aicore__ inline int32_t LowerBound(int32_t first, int32_t last, int32_t group)
    {
        while (first < last) {
            const int32_t mid = first + (last - first) / 2;
            if (ids_.GetValue(mid) < group) {
                first = mid + 1;
            } else {
                last = mid;
            }
        }
        return first;
    }

    __aicore__ inline void CopyUpdates(int64_t offset, int64_t width, int32_t cols, int32_t rows)
    {
        auto local = updates_.template AllocTensor<T>();
        if (width == cols && cols % DMA_COLUMNS == 0) {
            DataCopyPad(local, src_[offset], {1, static_cast<uint32_t>(rows * cols * sizeof(T)), 0, 0, 0},
                        DataCopyPadExtParams<T>{false, 0, 0, 0});
        } else {
            DataCopyPad(local, src_[offset],
                        {static_cast<uint16_t>(rows), static_cast<uint32_t>(cols * sizeof(T)),
                         static_cast<uint32_t>((width - cols) * sizeof(T)), 0, 0},
                        DataCopyPadExtParams<T>{false, 0, 0, 0});
        }
        updates_.EnQue(local);
    }

    __aicore__ inline void Process(TPipe& pipe, LocalTensor<T> output, LocalTensor<float> state, int64_t dstOffset,
        int64_t srcOffset, int64_t width, int32_t cols, int32_t rows, int32_t rowsPerCopy)
    {
        const DataCopyExtParams outCopy{1, static_cast<uint32_t>(cols * sizeof(T)), 0, 0, 0};
        DataCopyPad(output, dst_[dstOffset], outCopy, DataCopyPadExtParams<T>{false, 0, 0, 0});
        int32_t count = static_cast<int32_t>(Min(rows, rowsPerCopy));
        CopyUpdates(srcOffset, width, cols, count);
        Sync<HardEvent::MTE2_V>(pipe);
        const int32_t pitch = (cols + DMA_COLUMNS - 1) / DMA_COLUMNS * DMA_COLUMNS;
        auto dst = reinterpret_cast<__ubuf__ T*>(output.GetPhyAddr());
        auto acc = reinterpret_cast<__ubuf__ float*>(state.GetPhyAddr());
        for (int32_t row = 0; row < rows;) {
            const int32_t next = row + count;
            const int32_t nextCount = static_cast<int32_t>(Min(rows - next, rowsPerCopy));
            if (nextCount != 0) {
                CopyUpdates(srcOffset + next * width, width, cols, nextCount);
            }
            auto local = updates_.template DeQue<T>();
            Accumulate(dst, acc, reinterpret_cast<__ubuf__ T*>(local.GetPhyAddr()),
                       cols, pitch, count, row == 0, next == rows);
            updates_.FreeTensor(local);
            row = next;
            count = nextCount;
        }
        Sync<HardEvent::V_MTE3>(pipe);
        DataCopyPad(dst_[dstOffset], output, outCopy);
        Sync<HardEvent::MTE3_MTE2>(pipe);
    }

    static __aicore__ inline void Accumulate(__ubuf__ T* dst, __ubuf__ float* state, __ubuf__ T* updates,
        uint16_t cols, uint16_t pitch, uint16_t rows, bool first, bool last)
    {
        __VEC_SCOPE__
        {
            uint32_t remaining = cols;
            for (uint16_t col = 0; col < cols; col += LANES) {
                auto mask = Reg::UpdateMask<float>(remaining);
                Reg::RegTensor<float> sum, update;
                Reg::RegTensor<T> packed;
                if (first) {
                    Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(packed, dst + col);
                    Reg::Cast<float, T, TO_FLOAT>(sum, packed, mask);
                } else {
                    Reg::LoadAlign(sum, state + col);
                }
                for (uint16_t row = 0; row < rows; ++row) {
                    Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(packed, updates + row * pitch + col);
                    Reg::Cast<float, T, TO_FLOAT>(update, packed, mask);
                    Reg::Add(sum, sum, update, mask);
                }
                if (last) {
                    Reg::Cast<T, float, FROM_FLOAT>(packed, sum, mask);
                    Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(dst + col, packed, mask);
                } else {
                    Reg::StoreAlign(state + col, sum, mask);
                }
            }
        }
    }

    GlobalTensor<T> src_, dst_;
    GlobalTensor<IndexT> ids_;
    TQue<QuePosition::VECIN, 2> updates_;
    TBuf<QuePosition::VECCALC> output_, state_;
};
} // namespace SortedSegmentSum

#endif
