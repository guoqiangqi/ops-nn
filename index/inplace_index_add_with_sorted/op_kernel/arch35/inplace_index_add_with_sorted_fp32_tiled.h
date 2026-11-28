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
#include "inplace_index_add_with_sorted_tiling_key.h"

template <typename IndexT>
class InplaceIndexAddWithSortedFp32Tiled {
public:
    __aicore__ inline void Run(GM_ADDR var, GM_ADDR value, GM_ADDR sortedIndices, GM_ADDR pos,
                               GM_ADDR alpha, bool hasAlpha)
    {
        using namespace AscendC;
        const int32_t group = GetBlockIdx() * TILE_GROUPS;
        if (group >= GROUPS) {
            return;
        }

        GlobalTensor<IndexT> indices, positions;
        indices.SetGlobalBuffer(reinterpret_cast<__gm__ IndexT*>(sortedIndices), ROWS);
        positions.SetGlobalBuffer(reinterpret_cast<__gm__ IndexT*>(pos), ROWS);
        GlobalTensor<float> destination, source;
        destination.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(var), GROUPS * WIDTH);
        source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(value), ROWS * WIDTH);

        TPipe pipe;
        TBuf<QuePosition::VECCALC> scratch, output, metadata;
        pipe.InitBuffer(scratch, TILE_ROWS * WIDTH * sizeof(float));
        pipe.InitBuffer(output, TILE_GROUPS * WIDTH * sizeof(float));
        pipe.InitBuffer(metadata, 2 * WINDOW * sizeof(IndexT));
        auto out = output.Get<float>();
        DataCopy(out, destination[group * WIDTH], TILE_GROUPS * WIDTH);

        if (!hasAlpha && MatchesTile(pipe, metadata.Get<IndexT>(), indices, positions, group)) {
            auto rows = scratch.Get<float>();
            DataCopy(rows, source[group * ROWS_PER_GROUP * WIDTH], TILE_ROWS * WIDTH);
            Sync<HardEvent::MTE2_V>(pipe);
            AccumulateTile((__ubuf__ float*)out.GetPhyAddr(), (__ubuf__ float*)rows.GetPhyAddr());
        } else {
            float scale = 1.0f;
            if (hasAlpha) {
                GlobalTensor<float> alphaGm;
                alphaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alpha), 1);
                scale = alphaGm.GetValue(0);
            }
            auto fullMetadata = scratch.Get<IndexT>();
            auto row = scratch.Get<float>()[2 * ROWS * sizeof(IndexT) / sizeof(float)];
            AccumulateIrregular(pipe, out, row, fullMetadata, indices, positions, source, group, scale);
        }

        Sync<HardEvent::V_MTE3>(pipe);
        DataCopy(destination[group * WIDTH], out, TILE_GROUPS * WIDTH);
    }

private:
    static constexpr int32_t ROWS = 2800;
    static constexpr int32_t GROUPS = 200;
    static constexpr int32_t WIDTH = 768;
    static constexpr int32_t ROWS_PER_GROUP = ROWS / GROUPS;
    static constexpr int32_t TILE_GROUPS = SORTED_FP32_2800_GROUPS_PER_BLOCK;
    static constexpr int32_t TILE_ROWS = TILE_GROUPS * ROWS_PER_GROUP;
    static constexpr int32_t ALIGNED_COUNT = 32 / sizeof(IndexT);
    static constexpr int32_t WINDOW = TILE_ROWS + 2 * ALIGNED_COUNT;
    static constexpr int32_t LANES = platform::GetVRegSize() / sizeof(float);
    static_assert(GROUPS % TILE_GROUPS == 0 && TILE_ROWS % ALIGNED_COUNT == 0 && WIDTH % LANES == 0,
                  "Each block must cover a whole aligned tile");
    static_assert(2 * ROWS * sizeof(IndexT) + WIDTH * sizeof(float) <= TILE_ROWS * WIDTH * sizeof(float),
                  "The irregular path reuses the source tile buffer");

    template <AscendC::HardEvent Event>
    static __aicore__ inline void Sync(AscendC::TPipe& pipe)
    {
        auto event = static_cast<event_t>(pipe.FetchEventID(Event));
        AscendC::SetFlag<Event>(event);
        AscendC::WaitFlag<Event>(event);
    }

    static __aicore__ inline bool MatchesTile(
        AscendC::TPipe& pipe, AscendC::LocalTensor<IndexT> local,
        const AscendC::GlobalTensor<IndexT>& indices, const AscendC::GlobalTensor<IndexT>& positions,
        int32_t group)
    {
        using namespace AscendC;
        const int32_t begin = group * ROWS_PER_GROUP;
        const int32_t end = begin + TILE_ROWS;
        const int32_t windowBegin = begin == 0 ? begin : begin - ALIGNED_COUNT;
        const int32_t windowEnd = end == ROWS ? end : end + ALIGNED_COUNT;
        const int32_t offset = begin - windowBegin;
        DataCopy(local, indices[windowBegin], windowEnd - windowBegin);
        DataCopy(local[WINDOW], positions[windowBegin], windowEnd - windowBegin);
        Sync<HardEvent::MTE2_S>(pipe);

        // The input is sorted. A matching first and last index establishes the
        // whole interval, while its neighbors rule out rows beyond the tile.
        if ((begin != 0 && local.GetValue(offset - 1) >= group) ||
            (end != ROWS && local.GetValue(offset + TILE_ROWS) < group + TILE_GROUPS)) {
            return false;
        }
        for (int32_t g = 0; g < TILE_GROUPS; ++g) {
            const int32_t first = offset + g * ROWS_PER_GROUP;
            if (local.GetValue(first) != group + g ||
                local.GetValue(first + ROWS_PER_GROUP - 1) != group + g) {
                return false;
            }
        }
        for (int32_t i = 0; i < TILE_ROWS; ++i) {
            if (local.GetValue(WINDOW + offset + i) != begin + i) {
                return false;
            }
        }
        return true;
    }

    static __simd_vf__ inline void AccumulateTile(__ubuf__ float* out, __ubuf__ float* rows)
    {
        using namespace AscendC;
        uint32_t lanes = LANES;
        auto mask = Reg::UpdateMask<float>(lanes);
        for (uint16_t g = 0; g < TILE_GROUPS; ++g) {
            for (uint16_t col = 0; col < WIDTH; col += LANES) {
                Reg::RegTensor<float> sum, value;
                Reg::LoadAlign(sum, out + g * WIDTH + col);
                for (uint16_t atom = 0; atom < ROWS_PER_GROUP; ++atom) {
                    Reg::LoadAlign(value, rows + (g * ROWS_PER_GROUP + atom) * WIDTH + col);
                    Reg::Add(sum, sum, value, mask);
                }
                Reg::StoreAlign(out + g * WIDTH + col, sum, mask);
            }
        }
    }

    static __aicore__ inline void AccumulateIrregular(
        AscendC::TPipe& pipe, AscendC::LocalTensor<float> out, AscendC::LocalTensor<float> row,
        AscendC::LocalTensor<IndexT> metadata, const AscendC::GlobalTensor<IndexT>& indices,
        const AscendC::GlobalTensor<IndexT>& positions, const AscendC::GlobalTensor<float>& source,
        int32_t group, float scale)
    {
        using namespace AscendC;
        DataCopy(metadata, indices, ROWS);
        DataCopy(metadata[ROWS], positions, ROWS);
        Sync<HardEvent::MTE2_S>(pipe);

        int32_t begin = LowerBound(metadata, group);
        for (int32_t g = 0; g < TILE_GROUPS; ++g) {
            const int32_t end = LowerBound(metadata, group + g + 1);
            auto acc = out[g * WIDTH];
            for (int32_t i = begin; i < end; ++i) {
                const auto offset = static_cast<int64_t>(metadata.GetValue(ROWS + i)) * WIDTH;
                DataCopy(row, source[offset], WIDTH);
                Sync<HardEvent::MTE2_V>(pipe);
                if (scale != 1.0f) {
                    Muls(row, row, scale, WIDTH);
                    PipeBarrier<PIPE_V>();
                }
                Add(acc, acc, row, WIDTH);
                Sync<HardEvent::V_MTE2>(pipe);
            }
            begin = end;
        }
    }

    static __aicore__ inline int32_t LowerBound(const AscendC::LocalTensor<IndexT>& indices, int32_t group)
    {
        int32_t first = 0;
        int32_t last = ROWS;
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
