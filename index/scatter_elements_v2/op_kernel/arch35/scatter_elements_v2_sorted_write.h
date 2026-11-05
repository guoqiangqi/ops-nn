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
 * \file scatter_elements_v2_sorted_write.h
 * \brief CB5: rank-1 / reduction=none sorted-write path (per-core private tile buckets + bulk merge).
 *
 * Design reference: docs/DESIGN.md 6.5, probe evidence docs/probes/combo-CB5.md.
 *
 * Phase A (per core, private):
 *   every core buckets its contiguous index chunk by `tile = idx >> tileBits` into a private
 *   fixed-capacity segment `entries[(tile*cores + core)*cap + slot]`.  One high-digit radix pass
 *   is sufficient for reduction=none (any-winner) because entries inside one tile need no order.
 *   Bucket full -> direct `asc_stcg` store to y (correct; the merge loads y after the barrier).
 * Phase B (per core, disjoint output tiles):
 *   load the current y tile (self), let the SIMT threads deposit the bucket values into the UB
 *   tile, then write the whole tile back with one coalesced MTE3 copy.
 *
 * Cross-core rules implemented here:
 *   - Phase A writes go through the SIMT DCache; `PipeBarrier<PIPE_ALL>` + `SyncAll` flush and
 *     order them before Phase B reads any other core's buckets.
 *   - SIMT UB writes -> MTE3 read needs `PipeBarrier<PIPE_ALL>` (probe CB5 §2 constraint).
 *   - one merge slab never crosses a 32KB UB byte offset (the SIMT store/vector path needs the
 *     UB offset below 2^15 on this stack; case10/11 tiles are merged in two slabs).
 *   - the number of SIMT UB counters is `tiles <= 2048` (hardware limit, probe CB5 §2).
 *   - no per-core SIMT counter is shared across cores and Phase B never writes another core's tile.
 */

#ifndef ASCENDC_SCATTER_ELEMENTS_V2_SORTED_WRITE_H_
#define ASCENDC_SCATTER_ELEMENTS_V2_SORTED_WRITE_H_

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_sync_functions.h"

namespace ScatterElements {
using namespace AscendC;

constexpr int64_t SORTED_THREADS = 1024;
constexpr int64_t SORTED_MAX_BINS = 2048;
constexpr int64_t SORTED_MAX_TILE_BYTES = 65536;
constexpr int64_t SORTED_COPY_BYTES = 32768;
constexpr int64_t SORTED_UB_ALIGN = 32;

__aicore__ inline int64_t SortedAlignUp(int64_t value, int64_t align)
{
    return (value + align - 1) / align * align;
}

template <typename VAL_T, typename IDX_T, typename ENTRY_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SORTED_THREADS) inline void SortedBucketVf(
    __gm__ IDX_T* indices, __gm__ VAL_T* updates, __gm__ ENTRY_T* entries, __gm__ uint32_t* counts, __gm__ VAL_T* y,
    __ubuf__ uint32_t* cntUb, int64_t allAxis, int64_t chunk, int64_t tiles, int64_t cap, int64_t tileBits, int64_t cores)
{
    const int64_t block = static_cast<int64_t>(blockIdx.x);
    for (int64_t t = threadIdx.x; t < tiles; t += blockDim.x) {
        cntUb[t] = 0;
    }
    asc_syncthreads();

    const int64_t begin = block * chunk;
    const int64_t end = (begin + chunk < allAxis) ? (begin + chunk) : allAxis;
    const uint64_t mask = (static_cast<uint64_t>(1) << tileBits) - 1;
    for (int64_t i = begin + threadIdx.x; i < end; i += blockDim.x) {
        const uint32_t v = static_cast<uint32_t>(indices[i]);
        const uint32_t tile = v >> tileBits;
        const uint32_t slot = asc_atomic_add(&cntUb[tile], 1u);
        if (static_cast<int64_t>(slot) < cap) {
            ENTRY_T packed;
            if constexpr (sizeof(ENTRY_T) == 4) {
                packed = static_cast<ENTRY_T>((static_cast<uint64_t>(v & static_cast<uint32_t>(mask)) << 16) |
                                              static_cast<uint64_t>(updates[i]));
            } else {
                packed = static_cast<ENTRY_T>((static_cast<uint64_t>(v & static_cast<uint32_t>(mask)) << 32) |
                                              static_cast<uint64_t>(updates[i]));
            }
            entries[((static_cast<int64_t>(tile) * cores + block) * cap + static_cast<int64_t>(slot))] = packed;
        } else {
            // Overflow fallback: a direct store.  Phase B loads this tile after the global
            // barrier, so the fallback value is preserved by the merge.
            y[static_cast<int64_t>(v)] = updates[i];
        }
    }
    asc_syncthreads();
    asc_threadfence();
    asc_syncthreads();
    for (int64_t t = threadIdx.x; t < tiles; t += blockDim.x) {
        counts[block * tiles + t] = cntUb[t];
    }
}

template <typename VAL_T, typename ENTRY_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SORTED_THREADS) inline void SortedMergeVf(
    __ubuf__ VAL_T* tileUb, __gm__ ENTRY_T* entries, __gm__ uint32_t* counts, int64_t tile, int64_t capShift,
    int64_t cap, int64_t tiles, int64_t cores, int64_t chunkBase, int64_t chunkValid)
{
    const int64_t slots = cores * cap;
    const int64_t capMask = cap - 1;
    const int64_t chunkEnd = chunkBase + chunkValid;
    for (int64_t p = threadIdx.x; p < slots; p += blockDim.x) {
        const int64_t block = p >> capShift;
        const int64_t slot = p & capMask;
        const uint32_t count = counts[block * tiles + tile];
        if (slot < static_cast<int64_t>(count)) {
            const ENTRY_T packed = entries[(tile * cores + block) * cap + slot];
            uint32_t low;
            VAL_T value;
            if constexpr (sizeof(ENTRY_T) == 4) {
                low = static_cast<uint32_t>(packed) >> 16;
                value = static_cast<VAL_T>(static_cast<uint32_t>(packed) & 0xFFFFu);
            } else {
                low = static_cast<uint32_t>(static_cast<uint64_t>(packed) >> 32);
                value = static_cast<VAL_T>(static_cast<uint64_t>(packed) & 0xFFFFFFFFull);
            }
            // Merge one <=32KB byte slab at a time: UB byte offsets stay below 2^15, which the
            // SIMT store / vector copy path requires on this stack.
            if (static_cast<int64_t>(low) >= chunkBase && static_cast<int64_t>(low) < chunkEnd) {
                tileUb[static_cast<int64_t>(low) - chunkBase] = value;
            }
        }
    }
}

template <typename VAL_T, typename IDX_T>
class KernelScatterElementsSortedWrite {
public:
    __aicore__ inline KernelScatterElementsSortedWrite(const ScatterElementsV2AscTilingData* tilingData, TPipe* pipe)
        : tilingData_(tilingData), pipe_(pipe)
    {}

    __aicore__ inline void Init(GM_ADDR indices, GM_ADDR updates, GM_ADDR y, GM_ADDR userWorkspace)
    {
        indices_ = reinterpret_cast<__gm__ IDX_T*>(indices);
        updates_ = reinterpret_cast<__gm__ VAL_T*>(updates);
        y_ = reinterpret_cast<__gm__ VAL_T*>(y);
        userWorkspace_ = userWorkspace;
    }

    __aicore__ inline void Process()
    {
        if constexpr (sizeof(VAL_T) <= 2) {
            ProcessImpl<uint32_t>();
        } else {
            ProcessImpl<uint64_t>();
        }
    }

private:
    template <typename ENTRY_T>
    __aicore__ inline void ProcessImpl()
    {
        const int64_t allAxis = tilingData_->allAxis;
        const int64_t dataAxis = tilingData_->dataAxis;
        const int64_t tiles = static_cast<int64_t>(tilingData_->sortTiling.tileCount);
        const int64_t cap = static_cast<int64_t>(tilingData_->sortTiling.numTileData);
        const int64_t tileBits = static_cast<int64_t>(tilingData_->sortTiling.countMode);
        const int64_t capShift = static_cast<int64_t>(tilingData_->sortTiling.tmpUbSize);
        const int64_t cores = static_cast<int64_t>(tilingData_->sortTiling.activeCores);
        const int64_t chunk = static_cast<int64_t>(tilingData_->indicesNormBlockData);
        const int64_t block = static_cast<int64_t>(GetBlockIdx());
        if (allAxis <= 0 || dataAxis <= 0 || tiles <= 0 || tiles > SORTED_MAX_BINS || block >= cores) {
            return;
        }

        __gm__ ENTRY_T* entries = reinterpret_cast<__gm__ ENTRY_T*>(
            userWorkspace_ + static_cast<int64_t>(tilingData_->sortTiling.wsLinearIdxOff));
        __gm__ uint32_t* counts =
            reinterpret_cast<__gm__ uint32_t*>(userWorkspace_ + static_cast<int64_t>(tilingData_->sortTiling.wsSortedOff));

        // Phase A: per-core high-digit buckets.
        pipe_->InitBuffer(countBuf_, static_cast<uint32_t>(SORTED_MAX_BINS * sizeof(uint32_t)));
        LocalTensor<uint32_t> cntUb = countBuf_.Get<uint32_t>();
        Duplicate(cntUb, static_cast<uint32_t>(0), SORTED_MAX_BINS);
        PipeBarrier<PIPE_ALL>();
        DataSyncBarrier<MemDsbT::UB>();
        asc_vf_call<SortedBucketVf<VAL_T, IDX_T, ENTRY_T>>(
            dim3(SORTED_THREADS), indices_, updates_, entries, counts, y_,
            reinterpret_cast<__ubuf__ uint32_t*>(cntUb.GetPhyAddr()), allAxis, chunk, tiles, cap, tileBits, cores);

        // The bucket VF writes entries/counts/overflow through the SIMT DCache; flush it to GM
        // before the global barrier so every core sees the other cores' buckets.
        PipeBarrier<PIPE_ALL>();
        DataSyncBarrier<MemDsbT::ALL>();
        SyncAll();

        // Phase B: merge one bucket tile at a time into a coalesced output stream.
        pipe_->InitBuffer(tileBuf_, static_cast<uint32_t>(SORTED_MAX_TILE_BYTES));
        LocalTensor<VAL_T> tile = tileBuf_.Get<VAL_T>();
        GlobalTensor<VAL_T> yGlobal;
        yGlobal.SetGlobalBuffer(y_, dataAxis);

        const int64_t tileElems = static_cast<int64_t>(1) << tileBits;
        const int64_t perCore = (tiles + cores - 1) / cores;
        const int64_t tileBegin = block * perCore;
        const int64_t tileEnd = (tileBegin + perCore < tiles) ? (tileBegin + perCore) : tiles;

        for (int64_t t = tileBegin; t < tileEnd; ++t) {
            const int64_t base = t << tileBits;
            const int64_t valid = ((base + tileElems) < dataAxis) ? tileElems : (dataAxis - base);
            if (valid <= 0) {
                break;
            }
            DataCopyPadExtParams<VAL_T> padParams = {false, 0, 0, 0};
            constexpr int64_t elemsPerCopy =
                SORTED_COPY_BYTES / static_cast<int64_t>(sizeof(VAL_T));
            const int64_t slab = (tileElems < elemsPerCopy) ? tileElems : elemsPerCopy;
            for (int64_t chunkBase = 0; chunkBase < tileElems; chunkBase += slab) {
                const int64_t chunkValid =
                    ((chunkBase + slab) < valid) ? slab : (valid - chunkBase);
                if (chunkValid <= 0) {
                    break;
                }
                DataCopyExtParams loadParams = {
                    1, static_cast<uint32_t>(chunkValid * static_cast<int64_t>(sizeof(VAL_T))), 0, 0, 0};
                DataCopyPad(tile, yGlobal[base + chunkBase], loadParams, padParams);
                event_t mte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
                SetFlag<HardEvent::MTE2_V>(mte2ToV);
                WaitFlag<HardEvent::MTE2_V>(mte2ToV);
                DataSyncBarrier<MemDsbT::UB>();

                asc_vf_call<SortedMergeVf<VAL_T, ENTRY_T>>(
                    dim3(SORTED_THREADS), reinterpret_cast<__ubuf__ VAL_T*>(tile.GetPhyAddr()), entries, counts, t,
                    capShift, cap, tiles, cores, chunkBase, chunkValid);
                PipeBarrier<PIPE_ALL>();

                // The VF -> MTE3 hand-off is ordered by PipeBarrier<PIPE_ALL> above; the SIMT
                // dirty lines are flushed to UB, so MTE3 can read the bucket buffer directly
                // (removes the extra UB->UB copy and its 2*M bytes of traffic).
                DataCopyExtParams storeParams = {
                    1, static_cast<uint32_t>(chunkValid * static_cast<int64_t>(sizeof(VAL_T))), 0, 0, 0};
                DataCopyPad(yGlobal[base + chunkBase], tile, storeParams);
                event_t mte3ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
                SetFlag<HardEvent::MTE3_S>(mte3ToS);
                WaitFlag<HardEvent::MTE3_S>(mte3ToS);
            }
        }
    }

    const ScatterElementsV2AscTilingData* tilingData_;
    TPipe* pipe_;
    __gm__ IDX_T* indices_{nullptr};
    __gm__ VAL_T* updates_{nullptr};
    __gm__ VAL_T* y_{nullptr};
    GM_ADDR userWorkspace_{nullptr};
    TBuf<TPosition::VECCALC> countBuf_;
    TBuf<TPosition::VECCALC> tileBuf_;
};

} // namespace ScatterElements

#endif // ASCENDC_SCATTER_ELEMENTS_V2_SORTED_WRITE_H_
