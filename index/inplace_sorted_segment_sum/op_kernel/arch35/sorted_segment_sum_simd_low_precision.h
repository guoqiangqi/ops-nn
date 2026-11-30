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

        const int32_t baseOffset = reinterpret_cast<uint64_t>(var) % DMA_BYTES / sizeof(T);
        if (baseOffset == 0 && (data.groupsPerTile != 0 || data.lowPrecisionTile == LANES)) {
            const auto first = ids_.GetValue(0);
            // Sorted IDs with equal endpoints contain exactly one segment.
            if (data.innerSize >= LANES && data.innerSize % DMA_COLUMNS == 0 &&
                first == ids_.GetValue(data.indicesCount - 1)) {
                RunFlat(data, 0, static_cast<int32_t>(first));
                return;
            }
            if (data.groupsPerTile != 0) {
                RunWholeRows(data);
                return;
            }
        }
        RunFlat(data, baseOffset);
    }

private:
    __aicore__ inline void RunFlat(const SortedSegmentSumTilingData& data, int32_t baseOffset, int32_t onlyGroup = -1)
    {
        int32_t tile = onlyGroup >= 0 ? LANES : data.lowPrecisionTile;
        constexpr int32_t regularTile = SORTED_SEGMENT_SUM_TILE_COLUMNS;
        int32_t excludedGroup = -1;
        bool isolatedHotGroup = false;
        int64_t worker = GetBlockIdx();
        int64_t workerCount = data.usedCoreNum;
        bool tryPacked = tile > regularTile || (tile == regularTile && data.innerSize >= LANES &&
                                                data.innerSize < 384 && data.groupsPerTile == 0 &&
                                                data.uniformGroupRows > 0 && data.outputRows >= 2 * data.usedCoreNum);
        if (tryPacked) {
            const int32_t groups = static_cast<int32_t>(data.varDimNum);
            const int32_t rows = static_cast<int32_t>(data.indicesCount);
            const int32_t expected = data.uniformGroupRows;
            // Preserve smaller column fragments for clearly non-uniform input.
            if (!IsUniformRun(0, 1, expected, rows) || !IsUniformRun(groups / 2, 1, expected, rows) ||
                !IsUniformRun(groups - 1, 1, expected, rows)) {
                tile = regularTile;
                tryPacked = false;
            }
        } else if (baseOffset == 0 && tile == regularTile && data.groupsPerTile == 0 &&
                   data.outputRows < data.usedCoreNum && data.innerSize >= 512 && data.innerSize <= 2048 &&
                   data.innerSize % regularTile == 0 && data.outerCount * (data.innerSize / LANES) <= workerCount / 2 &&
                   data.indicesCount >= 512 && data.indicesCount >= 16 * data.varDimNum) {
            // A few probes detect a long sorted run hidden by the mean segment length.
            const int64_t span = Min(data.indicesCount / 4, 512);
            const int64_t step = data.indicesCount / 4;
            for (int64_t center = step; center <= 3 * step; center += step) {
                const int64_t first = center - span / 2;
                const auto group = ids_.GetValue(first);
                if (group != ids_.GetValue(first + span - 1)) {
                    continue;
                }
                // Give the long run its own cores; keep wide fragments for the short runs.
                const int64_t hotWorkers = data.outerCount * (data.innerSize / LANES);
                if (worker < hotWorkers) {
                    onlyGroup = static_cast<int32_t>(group);
                    workerCount = hotWorkers;
                    isolatedHotGroup = true;
                    tile = LANES;
                } else {
                    excludedGroup = static_cast<int32_t>(group);
                    worker -= hotWorkers;
                    workerCount -= hotWorkers;
                }
                break;
            }
        }
        const int32_t rowsPerCopy = tile <= LANES ? 128 : 16384 / tile;
        const int64_t tilesPerRow = (data.innerSize - 1) / tile + 1;
        const int64_t flatTaskCount = tile == data.lowPrecisionTile && data.groupsPerTile == 0 ?
                                          data.taskCount :
                                          (data.outputElements - 1) / tile + 2;
        const int64_t taskCount = onlyGroup >= 0 ? data.outerCount * tilesPerRow : flatTaskCount;
        TPipe pipe;
        const int32_t stateColumns = tile < LANES ? LANES : tile;
        const int32_t outputColumns = tryPacked ? tile + MAX_PACKED_FRAGMENTS * DMA_COLUMNS + LANES : stateColumns;
        const int32_t packedUpdates = tryPacked ? outputColumns * data.uniformGroupRows : 0;
        int32_t updateColumns = rowsPerCopy * tile + LANES;
        if (packedUpdates > updateColumns) {
            updateColumns = packedUpdates;
        }
        // A masked accumulation still loads a full register at a row tail.
        pipe.InitBuffer(updates_, 2, updateColumns * sizeof(T));
        pipe.InitBuffer(output_, outputColumns * sizeof(T));
        pipe.InitBuffer(state_, stateColumns * sizeof(float));
        const auto output = output_.Get<T>();
        const auto state = state_.Get<float>();
        const int32_t hotFirst = isolatedHotGroup ? LowerBound(0, data.indicesCount, onlyGroup) : 0;
        const int32_t hotLast = isolatedHotGroup ? LowerBound(hotFirst, data.indicesCount, onlyGroup + 1) :
                                                   static_cast<int32_t>(data.indicesCount);
        for (int64_t task = worker; task < taskCount; task += workerCount) {
            if (onlyGroup >= 0) {
                const int64_t batch = task / tilesPerRow;
                const int64_t col = task % tilesPerRow * tile;
                const int64_t dst = (batch * data.varDimNum + onlyGroup) * data.innerSize + col;
                const int64_t src = (batch * data.indicesCount + hotFirst) * data.innerSize + col;
                const int32_t cols = static_cast<int32_t>(Min(tile, data.innerSize - col));
                Process(pipe, output, state, dst, src, data.innerSize, cols, hotLast - hotFirst, rowsPerCopy);
                continue;
            }
            const int64_t start = task * tile - baseOffset;
            const int64_t begin = start < 0 ? 0 : start;
            const int64_t end = Min(start + tile, data.outputElements);
            if (tryPacked && begin < end && TryPackedUniform(pipe, output, state, data, begin, end)) {
                continue;
            }
            for (int64_t pos = begin; pos < end;) {
                const int64_t row = pos / data.innerSize;
                const int64_t col = pos % data.innerSize;
                const int32_t cols = static_cast<int32_t>(Min(end - pos, data.innerSize - col));
                const int64_t outer = row / data.varDimNum;
                const int32_t group = static_cast<int32_t>(row % data.varDimNum);
                if (group == excludedGroup) {
                    pos += cols;
                    continue;
                }
                int32_t first;
                int32_t last;
                if (data.uniformGroupRows != 0 && IsUniformRun(group, 1, data.uniformGroupRows, data.indicesCount)) {
                    first = group * data.uniformGroupRows;
                    last = first + data.uniformGroupRows;
                } else {
                    first = LowerBound(0, data.indicesCount, group);
                    last = LowerBound(first, data.indicesCount, group + 1);
                }
                if (first != last) {
                    Process(pipe, output, state, pos, (outer * data.indicesCount + first) * data.innerSize + col,
                            data.innerSize, cols, last - first, rowsPerCopy);
                }
                pos += cols;
            }
        }
    }

    __aicore__ inline void RunWholeRows(const SortedSegmentSumTilingData& data)
    {
        const int32_t width = static_cast<int32_t>(data.innerSize);
        const int32_t groupsPerTile = data.groupsPerTile;
        const int32_t uniformRows = data.uniformGroupRows;
        const int32_t rowsPerCopy = groupsPerTile * uniformRows;
        const int64_t tilesPerBatch = (data.varDimNum - 1) / groupsPerTile + 1;
        TPipe pipe;
        // A partial register at a row tail can read beyond its last valid element.
        pipe.InitBuffer(updates_, 2, (rowsPerCopy * width + LANES) * sizeof(T));
        pipe.InitBuffer(output_, (groupsPerTile * width + LANES) * sizeof(T));
        pipe.InitBuffer(state_, (width + LANES) * sizeof(float));
        const auto output = output_.Get<T>();
        const auto state = state_.Get<float>();
        for (int64_t task = GetBlockIdx(); task < data.taskCount; task += data.usedCoreNum) {
            const int64_t batch = task / tilesPerBatch;
            const int32_t group = static_cast<int32_t>((task % tilesPerBatch) * groupsPerTile);
            const int32_t count = static_cast<int32_t>(Min(groupsPerTile, data.varDimNum - group));
            const int64_t dst = (batch * data.varDimNum + group) * width;
            const int64_t src = batch * data.indicesCount * width;
            if (IsUniformRun(group, count, uniformRows, data.indicesCount)) {
                ProcessUniform(pipe, output, state, dst, src + static_cast<int64_t>(group) * uniformRows * width, width,
                               count, uniformRows);
                continue;
            }

            int32_t first = LowerBound(0, data.indicesCount, group);
            for (int32_t g = 0; g < count; ++g) {
                const int32_t last = LowerBound(first, data.indicesCount, group + g + 1);
                if (first != last) {
                    Process(pipe, output, state, dst + g * width, src + static_cast<int64_t>(first) * width, width,
                            width, last - first, rowsPerCopy);
                }
                first = last;
            }
        }
    }

    __aicore__ inline bool IsUniformRun(int32_t group, int32_t count, int32_t rows, int32_t sourceRows)
    {
        const int32_t first = group * rows;
        const int32_t end = (group + count) * rows;
        // The guessed outer boundaries must not truncate a longer run.
        if ((first != 0 && ids_.GetValue(first - 1) == group) ||
            (end != sourceRows && ids_.GetValue(end) == group + count - 1)) {
            return false;
        }
        for (int32_t i = 0; i < count; ++i) {
            const int32_t g = group + i;
            const int32_t first = g * rows;
            if (ids_.GetValue(first) != g || ids_.GetValue(first + rows - 1) != g) {
                return false;
            }
        }
        return true;
    }

    __aicore__ inline void ProcessUniform(TPipe& pipe, LocalTensor<T> output, LocalTensor<float> state,
                                          int64_t dstOffset, int64_t srcOffset, int32_t width, int32_t groups,
                                          int32_t rows)
    {
        const DataCopyExtParams outCopy{1, static_cast<uint32_t>(groups * width * sizeof(T)), 0, 0, 0};
        DataCopyPad(output, dst_[dstOffset], outCopy, DataCopyPadExtParams<T>{false, 0, 0, 0});
        CopyUpdates(srcOffset, width, width, groups * rows);
        auto local = updates_.template DeQue<T>();
        auto dst = reinterpret_cast<__ubuf__ T*>(output.GetPhyAddr());
        auto acc = reinterpret_cast<__ubuf__ float*>(state.GetPhyAddr());
        auto src = reinterpret_cast<__ubuf__ T*>(local.GetPhyAddr());
        for (int32_t g = 0; g < groups; ++g) {
            Accumulate(dst + g * width, acc, src + g * rows * width, width, width, rows, true, true);
        }
        updates_.FreeTensor(local);
        Sync<HardEvent::V_MTE3>(pipe);
        DataCopyPad(dst_[dstOffset], output, outCopy);
        Sync<HardEvent::MTE3_MTE2>(pipe);
    }

    __aicore__ inline bool TryPackedUniform(TPipe& pipe, LocalTensor<T> output, LocalTensor<float> state,
                                            const SortedSegmentSumTilingData& data, int64_t begin, int64_t end)
    {
        const int32_t rows = data.uniformGroupRows;
        const int64_t width = data.innerSize;
        const int64_t firstRow = begin / width;
        const int64_t lastRow = (end - 1) / width;
        const int64_t batch = firstRow / data.varDimNum;
        const int32_t group = static_cast<int32_t>(firstRow % data.varDimNum);
        const int32_t count = static_cast<int32_t>(lastRow - firstRow + 1);
        if (lastRow / data.varDimNum != batch || count > MAX_PACKED_FRAGMENTS ||
            !IsUniformRun(group, count, rows, data.indicesCount)) {
            return false;
        }

        struct Fragment {
            int64_t dstOffset;
            int32_t ubOffset;
            uint16_t cols;
            uint16_t pitch;
        };
        Fragment fragments[MAX_PACKED_FRAGMENTS];
        auto updates = updates_.template AllocTensor<T>();
        int32_t ubOffset = 0;
        int64_t pos = begin;
        for (int32_t i = 0; i < count; ++i) {
            const int64_t col = pos % width;
            const uint16_t cols = static_cast<uint16_t>(Min(end - pos, width - col));
            const uint16_t pitch = (cols + DMA_COLUMNS - 1) / DMA_COLUMNS * DMA_COLUMNS;
            const uint32_t bytes = cols * sizeof(T);
            const int64_t src = (batch * data.indicesCount + static_cast<int64_t>(group + i) * rows) * width + col;
            fragments[i] = {pos, ubOffset, cols, pitch};
            DataCopyPad(output[ubOffset], dst_[pos], {1, bytes, 0, 0, 0}, DataCopyPadExtParams<T>{false, 0, 0, 0});
            DataCopyPad(updates[ubOffset * rows], src_[src],
                        {static_cast<uint16_t>(rows), bytes, static_cast<uint32_t>((width - cols) * sizeof(T)), 0, 0},
                        DataCopyPadExtParams<T>{false, 0, 0, 0});
            pos += cols;
            ubOffset += pitch;
        }

        updates_.EnQue(updates);
        updates = updates_.template DeQue<T>();
        auto dst = reinterpret_cast<__ubuf__ T*>(output.GetPhyAddr());
        auto acc = reinterpret_cast<__ubuf__ float*>(state.GetPhyAddr());
        auto src = reinterpret_cast<__ubuf__ T*>(updates.GetPhyAddr());
        for (int32_t i = 0; i < count; ++i) {
            const auto& f = fragments[i];
            Accumulate(dst + f.ubOffset, acc, src + f.ubOffset * rows, f.cols, f.pitch, rows, true, true);
        }
        updates_.FreeTensor(updates);
        Sync<HardEvent::V_MTE3>(pipe);
        for (int32_t i = 0; i < count; ++i) {
            const auto& f = fragments[i];
            DataCopyPad(dst_[f.dstOffset], output[f.ubOffset], {1, static_cast<uint32_t>(f.cols * sizeof(T)), 0, 0, 0});
        }
        Sync<HardEvent::MTE3_MTE2>(pipe);
        return true;
    }

    // Large tiles span at most seven rows when C >= 384. A 256-element tile spans at most five
    // rows when C >= LANES.
    static constexpr int32_t MAX_PACKED_FRAGMENTS = 7;
    static constexpr uint32_t DMA_BYTES = 32;
    static constexpr uint32_t DMA_COLUMNS = DMA_BYTES / sizeof(T);
    static constexpr uint32_t LANES = platform::GetVRegSize() / sizeof(float);
    static constexpr Reg::CastTrait TO_FLOAT = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait FROM_FLOAT = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                                  Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

    static __aicore__ inline int64_t Min(int64_t a, int64_t b) { return a < b ? a : b; }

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
            Accumulate(dst, acc, reinterpret_cast<__ubuf__ T*>(local.GetPhyAddr()), cols, pitch, count, row == 0,
                       next == rows);
            updates_.FreeTensor(local);
            row = next;
            count = nextCount;
        }
        Sync<HardEvent::V_MTE3>(pipe);
        DataCopyPad(dst_[dstOffset], output, outCopy);
        Sync<HardEvent::MTE3_MTE2>(pipe);
    }

    static __aicore__ inline void Accumulate(__ubuf__ T* dst, __ubuf__ float* state, __ubuf__ T* updates, uint16_t cols,
                                             uint16_t pitch, uint16_t rows, bool first, bool last)
    {
        __VEC_SCOPE__
        {
            uint32_t remaining = cols;
            const uint16_t vectors = (cols + LANES - 1) / LANES;
            for (uint16_t vector = 0; vector < vectors; ++vector) {
                const uint16_t col = vector * LANES;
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
