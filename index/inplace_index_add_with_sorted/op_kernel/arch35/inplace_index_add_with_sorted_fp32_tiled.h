/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INPLACE_INDEX_ADD_WITH_SORTED_FP32_TILED_H
#define INPLACE_INDEX_ADD_WITH_SORTED_FP32_TILED_H

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "inplace_index_add_with_sorted_struct.h"
#include "inplace_index_add_with_sorted_tiling_key.h"

template <typename IndexT>
class InplaceIndexAddWithSortedFp32Tiled {
public:
    __aicore__ inline void Run(GM_ADDR var, GM_ADDR value, GM_ADDR sortedIndices, GM_ADDR pos,
                               GM_ADDR alpha, const InplaceIndexAddWithSortedTilingData& tiling)
    {
        using namespace AscendC;
        rowCount_ = static_cast<int32_t>(tiling.indicesCount);
        groupCount_ = static_cast<int32_t>(tiling.varDimNum);
        uniformRows_ = tiling.uniformGroupRows;
        hasPositions_ = tiling.hasPositions != 0;
        if (rowCount_ == 0) {
            return;
        }
        indices_.SetGlobalBuffer(reinterpret_cast<__gm__ IndexT*>(sortedIndices), rowCount_);
        if (hasPositions_) {
            positions_.SetGlobalBuffer(reinterpret_cast<__gm__ IndexT*>(pos), rowCount_);
        }
        source_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(value), RowOffset(rowCount_));
        GlobalTensor<float> destination;
        destination.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(var), RowOffset(groupCount_));

        TPipe pipe;
        TBuf<QuePosition::VECCALC> scratch, output, metadata;
        pipe.InitBuffer(scratch, TILE_ROWS * WIDTH * sizeof(float));
        pipe.InitBuffer(output, MAX_TILE_GROUPS * WIDTH * sizeof(float));
        pipe.InitBuffer(metadata, 2 * WINDOW_ROWS * sizeof(IndexT));
        auto out = output.Get<float>();
        auto rows = scratch.Get<float>();
        auto indicesWindow = metadata.Get<IndexT>();
        auto positionsWindow = indicesWindow[WINDOW_ROWS];
        float scale = 1.0f;
        if (tiling.enableAlpha != 0) {
            GlobalTensor<float> alphaGm;
            alphaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alpha), 1);
            scale = alphaGm.GetValue(0);
        }
        const int32_t groupsPerTile = tiling.groupsPerTile;
        const int32_t stride = groupsPerTile * tiling.usedCoreNum;
        for (int64_t group = GetBlockIdx() * groupsPerTile; group < groupCount_; group += stride) {
            const int32_t remaining = groupCount_ - static_cast<int32_t>(group);
            const int32_t count = remaining < groupsPerTile ? remaining : groupsPerTile;
            DataCopy(out, destination[RowOffset(group)], count * WIDTH);
            if (scale == 1.0f && MatchesTile(pipe, indicesWindow, positionsWindow, group, count)) {
                DataCopy(rows, source_[RowOffset(group * uniformRows_)], count * uniformRows_ * WIDTH);
                Sync<HardEvent::MTE2_V>(pipe);
                AccumulateTile((__ubuf__ float*)out.GetPhyAddr(), (__ubuf__ float*)rows.GetPhyAddr(),
                               count, uniformRows_);
            } else {
                // An empty tile still has an outstanding destination read.
                Sync<HardEvent::MTE2_V>(pipe);
                AccumulateIrregular(pipe, out, rows, scratch.Get<IndexT>(), positionsWindow, group, count, scale);
            }
            Sync<HardEvent::V_MTE3>(pipe);
            DataCopy(destination[RowOffset(group)], out, count * WIDTH);
            if (group + stride < groupCount_) {
                Sync<HardEvent::MTE3_MTE2>(pipe);
            }
        }
    }

private:
    static constexpr int32_t WIDTH = 768;
    static constexpr int32_t MAX_TILE_GROUPS = SORTED_FP32_MAX_GROUPS_PER_TILE;
    // UB budget for source rows. Independent of the input shape.
    static constexpr int32_t TILE_ROWS = 56;
    static constexpr int32_t ALIGNED_COUNT = 32 / sizeof(IndexT);
    static constexpr int32_t WINDOW_ROWS = (TILE_ROWS + 2 + ALIGNED_COUNT - 1) / ALIGNED_COUNT * ALIGNED_COUNT;
    static constexpr int32_t INDEX_CACHE_ROWS = 4096;
    static constexpr int32_t INDEX_CACHE_FLOATS = INDEX_CACHE_ROWS * sizeof(IndexT) / sizeof(float);
    static constexpr int32_t CACHED_BATCH_ROWS = (TILE_ROWS * WIDTH - INDEX_CACHE_FLOATS) / WIDTH;
    static constexpr int32_t LANES = platform::GetVRegSize() / sizeof(float);
    static_assert(WIDTH % LANES == 0 && CACHED_BATCH_ROWS > 0 && INDEX_CACHE_ROWS % ALIGNED_COUNT == 0,
                  "The tile and index cache must accommodate aligned row copies");

    static __aicore__ inline int64_t RowOffset(int64_t row)
    {
        return row * WIDTH;
    }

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
        if (uniformRows_ == 0 || uniformRows_ > TILE_ROWS / count) {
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
            if (local.GetValue(first) != group + g ||
                local.GetValue(first + uniformRows_ - 1) != group + g) {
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

    static __simd_vf__ inline void AccumulateTile(
        __ubuf__ float* out, __ubuf__ float* rows, uint16_t count, uint16_t rowsPerGroup)
    {
        using namespace AscendC;
        uint32_t lanes = LANES;
        auto mask = Reg::UpdateMask<float>(lanes);
        for (uint16_t g = 0; g < count; ++g) {
            for (uint16_t col = 0; col < WIDTH; col += LANES) {
                Reg::RegTensor<float> sum, value;
                Reg::LoadAlign(sum, out + g * WIDTH + col);
                for (uint16_t atom = 0; atom < rowsPerGroup; ++atom) {
                    Reg::LoadAlign(value, rows + (g * rowsPerGroup + atom) * WIDTH + col);
                    Reg::Add(sum, sum, value, mask);
                }
                Reg::StoreAlign(out + g * WIDTH + col, sum, mask);
            }
        }
    }

    template <bool Scale>
    static __simd_vf__ inline void AccumulateBatch(
        __ubuf__ float* out, __ubuf__ float* rows, uint16_t count, float scale)
    {
        using namespace AscendC;
        uint32_t lanes = LANES;
        auto mask = Reg::UpdateMask<float>(lanes);
        for (uint16_t col = 0; col < WIDTH; col += LANES) {
            Reg::RegTensor<float> sum, value;
            Reg::LoadAlign(sum, out + col);
            for (uint16_t i = 0; i < count; ++i) {
                Reg::LoadAlign(value, rows + i * WIDTH + col);
                if constexpr (Scale) {
                    Reg::Muls(value, value, scale, mask);
                }
                Reg::Add(sum, sum, value, mask);
            }
            Reg::StoreAlign(out + col, sum, mask);
        }
    }

    __aicore__ inline void AccumulateIrregular(
        AscendC::TPipe& pipe, AscendC::LocalTensor<float> out, AscendC::LocalTensor<float> rows,
        AscendC::LocalTensor<IndexT> cache, AscendC::LocalTensor<IndexT> localPositions,
        int32_t group, int32_t tileGroups, float scale)
    {
        using namespace AscendC;
        const bool useCache = rowCount_ <= INDEX_CACHE_ROWS;
        int32_t capacity = TILE_ROWS;
        if (useCache) {
            CopyMetadata(cache, indices_, 0, rowCount_);
            Sync<HardEvent::MTE2_S>(pipe);
            rows = rows[INDEX_CACHE_FLOATS];
            capacity = CACHED_BATCH_ROWS;
        }

        int32_t begin = LowerBound(cache, useCache, 0, group);
        for (int32_t g = 0; g < tileGroups; ++g) {
            const int32_t end = LowerBound(cache, useCache, begin, group + g + 1);
            auto acc = out[g * WIDTH];
            for (int32_t batchBegin = begin; batchBegin < end;) {
                const int32_t remaining = end - batchBegin;
                const int32_t count = remaining < capacity ? remaining : capacity;
                const int32_t batchEnd = batchBegin + count;
                if (hasPositions_) {
                    CopyMetadata(localPositions, positions_, batchBegin, count);
                    Sync<HardEvent::MTE2_S>(pipe);
                    CopyPositionRuns(rows, localPositions, count);
                } else {
                    DataCopy(rows, source_[RowOffset(batchBegin)], count * WIDTH);
                }
                Sync<HardEvent::MTE2_V>(pipe);
                auto accPtr = (__ubuf__ float*)acc.GetPhyAddr();
                auto rowsPtr = (__ubuf__ float*)rows.GetPhyAddr();
                if (scale == 1.0f) {
                    AccumulateBatch<false>(accPtr, rowsPtr, count, scale);
                } else {
                    AccumulateBatch<true>(accPtr, rowsPtr, count, scale);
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
            DataCopy(rows[i * WIDTH], source_[RowOffset(position)], (next - i) * WIDTH);
            i = next;
        }
    }

    __aicore__ inline int32_t LowerBound(
        const AscendC::LocalTensor<IndexT>& cache, bool useCache, int32_t first, int32_t group)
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
    bool hasPositions_{false};
};

#endif
