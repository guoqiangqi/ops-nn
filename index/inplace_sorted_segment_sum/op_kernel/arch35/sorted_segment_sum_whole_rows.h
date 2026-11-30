/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SORTED_SEGMENT_SUM_WHOLE_ROWS_H
#define SORTED_SEGMENT_SUM_WHOLE_ROWS_H

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "sorted_segment_sum_tiling_data.h"

template <typename IndexT, bool LegacyMetadata = false>
class SortedSegmentSumWholeRows {
public:
    template <typename TilingData>
    __aicore__ inline void Run(GM_ADDR var, GM_ADDR value, GM_ADDR sortedIndices, GM_ADDR pos, GM_ADDR alpha,
                               const TilingData& tiling, int32_t width, int64_t outerCount)
    {
        using namespace AscendC;
        rowCount_ = static_cast<int32_t>(tiling.indicesCount);
        groupCount_ = static_cast<int32_t>(tiling.varDimNum);
        uniformRows_ = tiling.uniformGroupRows;
        width_ = width;
        const int32_t budgetRows = SCRATCH_FLOATS / width_;
        tileRows_ = budgetRows < MAX_TILE_ROWS ? budgetRows : MAX_TILE_ROWS;
        if (rowCount_ == 0) {
            return;
        }
        indices_.SetGlobalBuffer(reinterpret_cast<__gm__ IndexT*>(sortedIndices), rowCount_);
        if constexpr (LegacyMetadata) {
            hasPositions_ = tiling.hasPositions != 0;
            if (hasPositions_) {
                positions_.SetGlobalBuffer(reinterpret_cast<__gm__ IndexT*>(pos), rowCount_);
            }
        }
        source_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(value), outerCount * RowOffset(rowCount_));
        GlobalTensor<float> destination;
        destination.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(var), outerCount * RowOffset(groupCount_));

        TPipe pipe;
        TBuf<QuePosition::VECCALC> scratch, output, metadata;
        pipe.InitBuffer(scratch, tileRows_ * width_ * sizeof(float));
        pipe.InitBuffer(output, tiling.groupsPerTile * width_ * sizeof(float));
        pipe.InitBuffer(metadata, (LegacyMetadata ? 2 : 1) * WINDOW_ROWS * sizeof(IndexT));
        auto out = output.Get<float>();
        auto rows = scratch.Get<float>();
        auto indicesWindow = metadata.Get<IndexT>();
        auto positionsWindow = indicesWindow;
        if constexpr (LegacyMetadata) {
            positionsWindow = indicesWindow[WINDOW_ROWS];
        }
        float scale = 1.0f;
        if constexpr (LegacyMetadata) {
            if (tiling.enableAlpha != 0) {
                GlobalTensor<float> alphaGm;
                alphaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alpha), 1);
                scale = alphaGm.GetValue(0);
            }
        }
        const int32_t groupsPerTile = tiling.groupsPerTile;
        const int32_t tilesPerOuter = (groupCount_ - 1) / groupsPerTile + 1;
        const int64_t taskCount = outerCount * tilesPerOuter;
        for (int64_t task = GetBlockIdx(); task < taskCount; task += tiling.usedCoreNum) {
            const int64_t outer = outerCount == 1 ? 0 : task / tilesPerOuter;
            const int32_t group = static_cast<int32_t>(task - outer * tilesPerOuter) * groupsPerTile;
            const int32_t remaining = groupCount_ - group;
            const int32_t count = remaining < groupsPerTile ? remaining : groupsPerTile;
            const int64_t dstRow = outer * groupCount_ + group;
            const int64_t srcRow = outer * rowCount_;
            DataCopy(out, destination[RowOffset(dstRow)], count * width_);
            if (scale == 1.0f && MatchesTile(pipe, indicesWindow, positionsWindow, group, count)) {
                DataCopy(rows, source_[RowOffset(srcRow + group * uniformRows_)], count * uniformRows_ * width_);
                Sync<HardEvent::MTE2_V>(pipe);
                AccumulateTile((__ubuf__ float*)out.GetPhyAddr(), (__ubuf__ float*)rows.GetPhyAddr(), count,
                               uniformRows_, width_);
            } else {
                // An empty tile still has an outstanding destination read.
                Sync<HardEvent::MTE2_V>(pipe);
                AccumulateIrregular(pipe, out, rows, scratch.Get<IndexT>(), positionsWindow, group, count, srcRow,
                                    scale);
            }
            Sync<HardEvent::V_MTE3>(pipe);
            DataCopy(destination[RowOffset(dstRow)], out, count * width_);
            if (task + tiling.usedCoreNum < taskCount) {
                Sync<HardEvent::MTE3_MTE2>(pipe);
            }
        }
    }

private:
    // UB budget for source rows. Independent of the input shape.
    static constexpr int32_t MAX_TILE_ROWS = 56;
    static constexpr int32_t SCRATCH_FLOATS = 43008;
    static constexpr int32_t ALIGNED_COUNT = 32 / sizeof(IndexT);
    static constexpr int32_t WINDOW_ROWS = (MAX_TILE_ROWS + 2 + ALIGNED_COUNT - 1) / ALIGNED_COUNT * ALIGNED_COUNT;
    static constexpr int32_t INDEX_CACHE_ROWS = 4096;
    static constexpr int32_t INDEX_CACHE_FLOATS = INDEX_CACHE_ROWS * sizeof(IndexT) / sizeof(float);
    static constexpr int32_t LANES = platform::GetVRegSize() / sizeof(float);
    static_assert((LegacyMetadata || LANES == SORTED_SEGMENT_SUM_REGISTER_COLUMNS) &&
                      INDEX_CACHE_ROWS % ALIGNED_COUNT == 0,
                  "The tile and index cache must accommodate aligned row copies");

    __aicore__ inline int64_t RowOffset(int64_t row) const { return row * width_; }

    template <AscendC::HardEvent Event>
    static __aicore__ inline void Sync(AscendC::TPipe& pipe)
    {
        auto event = static_cast<event_t>(pipe.FetchEventID(Event));
        AscendC::SetFlag<Event>(event);
        AscendC::WaitFlag<Event>(event);
    }

    static __aicore__ inline void CopyMetadata(AscendC::LocalTensor<IndexT> dst,
                                               const AscendC::GlobalTensor<IndexT>& src, int32_t begin, int32_t count)
    {
        using namespace AscendC;
        const DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(IndexT)), 0, 0, 0};
        const DataCopyPadExtParams<IndexT> padding{false, 0, 0, 0};
        DataCopyPad(dst, src[begin], params, padding);
    }

    __aicore__ inline bool MatchesTile(AscendC::TPipe& pipe, AscendC::LocalTensor<IndexT> local,
                                       AscendC::LocalTensor<IndexT> localPositions, int32_t group, int32_t count)
    {
        using namespace AscendC;
        if (uniformRows_ == 0 || uniformRows_ > tileRows_ / count) {
            return false;
        }
        const int32_t tileRows = count * uniformRows_;
        const int32_t begin = group * uniformRows_;
        const int32_t end = begin + tileRows;
        const int32_t windowBegin = begin == 0 ? begin : begin - 1;
        const int32_t windowEnd = end == rowCount_ ? end : end + 1;
        const int32_t offset = begin - windowBegin;
        CopyMetadata(local, indices_, windowBegin, windowEnd - windowBegin);
        if (hasPositions_) {
            CopyMetadata(localPositions, positions_, begin, tileRows);
        }
        Sync<HardEvent::MTE2_S>(pipe);

        // The input is sorted. A matching first and last index establishes the
        // whole interval, while its neighbors rule out rows beyond the tile.
        if ((begin != 0 && local.GetValue(offset - 1) >= group) ||
            (end != rowCount_ && local.GetValue(offset + tileRows) < group + count)) {
            return false;
        }
        for (int32_t g = 0; g < count; ++g) {
            const int32_t first = offset + g * uniformRows_;
            if (local.GetValue(first) != group + g || local.GetValue(first + uniformRows_ - 1) != group + g) {
                return false;
            }
        }
        if (hasPositions_) {
            for (int32_t i = 0; i < tileRows; ++i) {
                if (localPositions.GetValue(i) != begin + i) {
                    return false;
                }
            }
        }
        return true;
    }

    static __simd_vf__ inline void AccumulateTile(__ubuf__ float* out, __ubuf__ float* rows, uint16_t count,
                                                  uint16_t rowsPerGroup, uint16_t width)
    {
        using namespace AscendC;
        uint32_t lanes = LANES;
        auto mask = Reg::UpdateMask<float>(lanes);
        for (uint16_t g = 0; g < count; ++g) {
            for (uint16_t col = 0; col < width; col += LANES) {
                Reg::RegTensor<float> sum, value;
                Reg::LoadAlign(sum, out + g * width + col);
                for (uint16_t atom = 0; atom < rowsPerGroup; ++atom) {
                    Reg::LoadAlign(value, rows + (g * rowsPerGroup + atom) * width + col);
                    Reg::Add(sum, sum, value, mask);
                }
                Reg::StoreAlign(out + g * width + col, sum, mask);
            }
        }
    }

    template <bool Scale>
    static __simd_vf__ inline void AccumulateBatch(__ubuf__ float* out, __ubuf__ float* rows, uint16_t count,
                                                   uint16_t width, float scale)
    {
        using namespace AscendC;
        uint32_t lanes = LANES;
        auto mask = Reg::UpdateMask<float>(lanes);
        for (uint16_t col = 0; col < width; col += LANES) {
            Reg::RegTensor<float> sum, value;
            Reg::LoadAlign(sum, out + col);
            for (uint16_t i = 0; i < count; ++i) {
                Reg::LoadAlign(value, rows + i * width + col);
                if constexpr (Scale) {
                    Reg::Muls(value, value, scale, mask);
                }
                Reg::Add(sum, sum, value, mask);
            }
            Reg::StoreAlign(out + col, sum, mask);
        }
    }

    __aicore__ inline void AccumulateIrregular(AscendC::TPipe& pipe, AscendC::LocalTensor<float> out,
                                               AscendC::LocalTensor<float> rows, AscendC::LocalTensor<IndexT> cache,
                                               AscendC::LocalTensor<IndexT> localPositions, int32_t group,
                                               int32_t tileGroups, int64_t srcRow, float scale)
    {
        using namespace AscendC;
        const bool useCache = rowCount_ <= INDEX_CACHE_ROWS;
        int32_t capacity = tileRows_;
        if (useCache) {
            CopyMetadata(cache, indices_, 0, rowCount_);
            Sync<HardEvent::MTE2_S>(pipe);
            rows = rows[INDEX_CACHE_FLOATS];
            capacity = (tileRows_ * width_ - INDEX_CACHE_FLOATS) / width_;
        }

        int32_t begin = LowerBound(cache, useCache, 0, group);
        for (int32_t g = 0; g < tileGroups; ++g) {
            const int32_t end = LowerBound(cache, useCache, begin, group + g + 1);
            auto acc = out[g * width_];
            for (int32_t batchBegin = begin; batchBegin < end;) {
                const int32_t remaining = end - batchBegin;
                const int32_t count = remaining < capacity ? remaining : capacity;
                const int32_t batchEnd = batchBegin + count;
                if (hasPositions_) {
                    CopyMetadata(localPositions, positions_, batchBegin, count);
                    Sync<HardEvent::MTE2_S>(pipe);
                    CopyPositionRuns(rows, localPositions, count);
                } else {
                    DataCopy(rows, source_[RowOffset(srcRow + batchBegin)], count * width_);
                }
                Sync<HardEvent::MTE2_V>(pipe);
                auto accPtr = (__ubuf__ float*)acc.GetPhyAddr();
                auto rowsPtr = (__ubuf__ float*)rows.GetPhyAddr();
                if (scale == 1.0f) {
                    AccumulateBatch<false>(accPtr, rowsPtr, count, width_, scale);
                } else {
                    AccumulateBatch<true>(accPtr, rowsPtr, count, width_, scale);
                }
                Sync<HardEvent::V_MTE2>(pipe);
                batchBegin = batchEnd;
            }
            begin = end;
        }
    }

    __aicore__ inline void CopyPositionRuns(AscendC::LocalTensor<float> rows,
                                            const AscendC::LocalTensor<IndexT>& positions, int32_t count)
    {
        using namespace AscendC;
        // Pack each contiguous source run into UB in sorted-index order.
        for (int32_t i = 0; i < count;) {
            const auto position = static_cast<int64_t>(positions.GetValue(i));
            int32_t next = i + 1;
            while (next < count && positions.GetValue(next) == position + next - i) {
                ++next;
            }
            DataCopy(rows[i * width_], source_[RowOffset(position)], (next - i) * width_);
            i = next;
        }
    }

    __aicore__ inline int32_t LowerBound(const AscendC::LocalTensor<IndexT>& cache, bool useCache, int32_t first,
                                         int32_t group)
    {
        int32_t last = rowCount_;
        while (first < last) {
            const int32_t middle = first + (last - first) / 2;
            const auto index = useCache ? cache.GetValue(middle) : indices_.GetValue(middle);
            if (index < group) {
                first = middle + 1;
            } else {
                last = middle;
            }
        }
        return first;
    }

    AscendC::GlobalTensor<IndexT> indices_, positions_;
    AscendC::GlobalTensor<float> source_;
    int32_t rowCount_{0};
    int32_t groupCount_{0};
    int32_t uniformRows_{0};
    int32_t width_{0};
    int32_t tileRows_{0};
    bool hasPositions_{false};
};

#endif
