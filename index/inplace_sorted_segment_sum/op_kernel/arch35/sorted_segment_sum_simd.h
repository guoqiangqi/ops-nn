/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SORTED_SEGMENT_SUM_SIMD_H
#define SORTED_SEGMENT_SUM_SIMD_H

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "sorted_segment_sum_tiling_data.h"
#include "sorted_segment_sum_whole_rows.h"

namespace SortedSegmentSum {
using namespace AscendC;

template <typename IndexT>
class SimdSegmentSum {
public:
    __aicore__ inline void Run(GM_ADDR var, GM_ADDR source, GM_ADDR ids, const SortedSegmentSumTilingData& data)
    {
        if (data.groupsPerTile != 0) {
            SortedSegmentSumWholeRows<IndexT> wholeRows;
            wholeRows.Run(var, source, ids, nullptr, nullptr, data, static_cast<int32_t>(data.innerSize),
                          data.outerCount);
        } else if (data.innerSize % SORTED_SEGMENT_SUM_DMA_COLUMNS == 0) {
            RunStriped<true>(var, source, ids, data);
        } else {
            RunStriped<false>(var, source, ids, data);
        }
    }

private:
    template <bool Aligned>
    __aicore__ inline void RunStriped(GM_ADDR var, GM_ADDR source, GM_ADDR ids, const SortedSegmentSumTilingData& data)
    {
        if (data.indicesCount == 0 || data.taskCount == 0) {
            return;
        }
        indices_.SetGlobalBuffer(reinterpret_cast<__gm__ IndexT*>(ids), data.indicesCount);
        source_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(source));
        destination_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(var), data.outputElements);

        TPipe pipe;
        TBuf<QuePosition::VECCALC> accumulator;
        TBuf<QuePosition::VECCALC> updates;
        pipe.InitBuffer(accumulator, TILE_COLUMNS * sizeof(float));
        pipe.InitBuffer(updates, ROWS_PER_COPY * TILE_COLUMNS * sizeof(float));
        auto acc = accumulator.Get<float>();
        auto local = updates.Get<float>();

        for (int64_t task = GetBlockIdx(); task < data.taskCount; task += data.usedCoreNum) {
            if (data.columnTiles > 1) {
                const int64_t row = task / data.columnTiles;
                const int64_t col = task % data.columnTiles * TILE_COLUMNS;
                ProcessRow<Aligned>(pipe, acc, local, data, row, col, col + TILE_COLUMNS);
            } else {
                const int64_t firstRow = task * data.rowsPerTask;
                const int64_t nextRow = firstRow + data.rowsPerTask;
                const int64_t lastRow = nextRow < data.outputRows ? nextRow : data.outputRows;
                for (int64_t row = firstRow; row < lastRow; ++row) {
                    ProcessRow<Aligned>(pipe, acc, local, data, row, 0, data.innerSize);
                }
            }
        }
    }

    static constexpr int32_t LANES = platform::GetVRegSize() / sizeof(float);
    static constexpr int32_t DMA_COLUMNS = SORTED_SEGMENT_SUM_DMA_COLUMNS;
    static constexpr int32_t TILE_COLUMNS = SORTED_SEGMENT_SUM_TILE_COLUMNS;
    static constexpr int32_t ROWS_PER_COPY = 32;
    static_assert(TILE_COLUMNS % LANES == 0 && LANES % DMA_COLUMNS == 0);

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
            const int32_t middle = first + (last - first) / 2;
            if (indices_.GetValue(middle) < group) {
                first = middle + 1;
            } else {
                last = middle;
            }
        }
        return first;
    }

    static __simd_vf__ inline void Accumulate(__ubuf__ float* acc, __ubuf__ float* updates, uint16_t cols,
                                              uint16_t rows, uint16_t pitch)
    {
        uint32_t remaining = cols;
        for (uint16_t col = 0; col < cols; col += LANES) {
            auto mask = Reg::UpdateMask<float>(remaining);
            Reg::RegTensor<float> sum, update;
            Reg::LoadAlign(sum, acc + col);
            for (uint16_t row = 0; row < rows; ++row) {
                Reg::LoadAlign(update, updates + row * pitch + col);
                Reg::Add(sum, sum, update, mask);
            }
            Reg::StoreAlign(acc + col, sum, mask);
        }
    }

    template <bool Aligned>
    __aicore__ inline void ProcessRow(TPipe& pipe, LocalTensor<float> acc, LocalTensor<float> local,
                                      const SortedSegmentSumTilingData& data, int64_t outputRow, int64_t firstCol,
                                      int64_t endCol)
    {
        const int64_t outer = outputRow / data.varDimNum;
        const int32_t group = static_cast<int32_t>(outputRow % data.varDimNum);
        const int32_t rows = static_cast<int32_t>(data.indicesCount);
        const int32_t first = LowerBound(0, rows, group);
        const int32_t last = LowerBound(first, rows, group + 1);
        if (first == last) {
            return;
        }
        const int64_t width = data.innerSize;
        const int64_t lastCol = endCol < width ? endCol : width;
        const int64_t inputStart = outer * rows * width;
        const int64_t outputStart = outputRow * width;
        for (int64_t col = firstCol; col < lastCol; col += TILE_COLUMNS) {
            const int64_t remaining = lastCol - col;
            const int32_t cols = static_cast<int32_t>(remaining < TILE_COLUMNS ? remaining : TILE_COLUMNS);
            const uint32_t bytes = static_cast<uint32_t>(cols * sizeof(float));
            const int32_t pitch = (cols + LANES - 1) / LANES * LANES;
            const int32_t dmaCols = (cols + DMA_COLUMNS - 1) / DMA_COLUMNS * DMA_COLUMNS;
            const DataCopyExtParams oneRow{1, bytes, 0, 0, 0};
            const DataCopyPadExtParams<float> pad{false, 0, 0, 0};
            if constexpr (Aligned) {
                DataCopy(acc, destination_[outputStart + col], cols);
            } else {
                DataCopyPad(acc, destination_[outputStart + col], oneRow, pad);
            }

            for (int32_t row = first; row < last;) {
                const int32_t count = last - row < ROWS_PER_COPY ? last - row : ROWS_PER_COPY;
                const int64_t offset = inputStart + row * width + col;
                if (cols == width && pitch == cols) {
                    DataCopy(local, source_[offset], count * cols);
                } else {
                    // GM stride is in bytes. UB rows start on a register boundary.
                    const DataCopyExtParams copyParams{static_cast<uint16_t>(count), bytes,
                                                       static_cast<uint32_t>((width - cols) * sizeof(float)),
                                                       static_cast<uint32_t>((pitch - dmaCols) / DMA_COLUMNS), 0};
                    DataCopyPad(local, source_[offset], copyParams, pad);
                }
                Sync<HardEvent::MTE2_V>(pipe);
                Accumulate((__ubuf__ float*)acc.GetPhyAddr(), (__ubuf__ float*)local.GetPhyAddr(), cols, count, pitch);
                row += count;
                if (row < last) {
                    Sync<HardEvent::V_MTE2>(pipe);
                }
            }
            Sync<HardEvent::V_MTE3>(pipe);
            if constexpr (Aligned) {
                DataCopy(destination_[outputStart + col], acc, cols);
            } else {
                DataCopyPad(destination_[outputStart + col], acc, oneRow);
            }
            Sync<HardEvent::MTE3_MTE2>(pipe);
        }
    }

    GlobalTensor<IndexT> indices_;
    GlobalTensor<float> source_;
    GlobalTensor<float> destination_;
};
} // namespace SortedSegmentSum

#endif
