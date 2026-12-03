/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SCATTER_ELEMENTS_V2_BUCKET_H_
#define SCATTER_ELEMENTS_V2_BUCKET_H_
#include "scatter_elements_v2_bucket_config.h"
#include "scatter_elements_v2_common.h"

namespace ScatterElements {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace ScatterBucket {
using namespace ScatterBucketConfig;
constexpr uint32_t LANES = 32;
constexpr uint32_t OFFSET_BITS = 16;
constexpr uint32_t OFFSET_MASK = BUCKET - 1;
constexpr uint32_t SPARSE_LIMIT = 2048;
constexpr uint8_t INVALID_BUCKET = UINT8_MAX;
static_assert(ATOMIC_CHUNK < BUCKET && SORT_CHUNK < BUCKET && SMALL_CHUNK < BUCKET && MAX_BUCKETS % LANES == 0);
__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void Count(__ubuf__ uint32_t* meta, uint32_t n)
{
    uint32_t sum = 0;
    for (uint32_t g = threadIdx.x; g < n; g += LANES) {
        sum += meta[g] & OFFSET_MASK;
    }
    for (uint32_t d = LANES / 2; d > 0; d /= 2) {
        sum += asc_shfl_down(sum, d, LANES);
    }
    if (threadIdx.x == 0) {
        meta[n] = sum;
    }
}

template <bool Sparse, uint32_t Chunk>
__simt_vf__ __aicore__ LAUNCH_BOUND(1024) inline void Apply(__gm__ uint32_t* packed, __ubuf__ uint32_t* meta,
                                                            __ubuf__ uint16_t* ubVar, __gm__ uint16_t* gmVar,
                                                            uint32_t chunks)
{
    const uint32_t lane = threadIdx.x % 32;
    for (uint32_t g = threadIdx.x / 32; g < chunks; g += 32) {
        const uint32_t m = meta[g], end = m & OFFSET_MASK;
        const uint32_t first = g * Chunk + (m >> OFFSET_BITS);
        for (uint32_t k = lane; k < end; k += 32) {
            const auto p = asc_ldcg(packed + first + k);
            if constexpr (Sparse) {
                asc_stcg(gmVar + (p >> OFFSET_BITS), static_cast<uint16_t>(p));
            } else {
                ubVar[p >> OFFSET_BITS] = static_cast<uint16_t>(p);
            }
        }
    }
}
template <HardEvent e>
__aicore__ inline void Fence()
{
    SetFlag<e>(0);
    WaitFlag<e>(0);
}

__simt_vf__ __aicore__ LAUNCH_BOUND(USED_THREAD1024) inline void ScatterFromUb(__gm__ uint16_t* dst,
                                                                               __ubuf__ int64_t* idx,
                                                                               __ubuf__ uint16_t* src, uint32_t n,
                                                                               uint32_t varSize)
{
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        const auto pos = static_cast<uint64_t>(idx[i]);
        if (pos < varSize) {
            asc_stcg(dst + static_cast<uint32_t>(pos), src[i]);
        }
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void ClearHist(__ubuf__ uint32_t* hist) { hist[threadIdx.x] = 0; }
__simt_vf__ __aicore__ LAUNCH_BOUND(1024) inline void AssignRank(__ubuf__ int64_t* ix, __ubuf__ uint16_t* values,
                                                                 __ubuf__ uint32_t* hist, __ubuf__ uint32_t* records,
                                                                 __ubuf__ uint32_t* ranks, uint32_t len,
                                                                 uint32_t varSize)
{
    for (uint32_t j = threadIdx.x; j < len; j += 1024) {
        const auto rawIdx = static_cast<uint64_t>(ix[j]);
        if (rawIdx >= varSize) {
            ranks[j] = UINT32_MAX;
            continue;
        }
        const auto idx = static_cast<uint32_t>(rawIdx), b = idx >> OFFSET_BITS;
        const uint32_t rank = asc_atomic_add(hist + b, 1U);
        records[j] = (idx << OFFSET_BITS) | values[j];
        ranks[j] = (b << OFFSET_BITS) | rank;
    }
}
__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void Prefix(__ubuf__ uint32_t* hist, __ubuf__ uint32_t* start,
                                                           __gm__ uint32_t* dir, uint32_t chunk, uint32_t pitch,
                                                           uint32_t buckets)
{
    const uint32_t lane = threadIdx.x;
    uint32_t own = 0;
    constexpr uint32_t binsPerLane = MAX_BUCKETS / LANES;
    for (uint32_t j = 0; j < binsPerLane; ++j) {
        own += hist[lane * binsPerLane + j];
    }
    uint32_t s = own;
    for (uint32_t d = 1; d < 32; d *= 2) {
        const auto t = asc_shfl_up(s, d, 32);
        if (lane >= d) {
            s += t;
        }
    }
    s -= own;
    for (uint32_t j = 0; j < binsPerLane; ++j) {
        const uint32_t b = lane * binsPerLane + j;
        if (b < buckets) {
            auto h = hist[b];
            start[b] = s;
            asc_stcg(dir + b * pitch + chunk, (s << OFFSET_BITS) | h);
            s += h;
        }
    }
}
__simt_vf__ __aicore__ LAUNCH_BOUND(1024) inline void Group(__ubuf__ uint32_t* records, __ubuf__ uint32_t* ranks,
                                                            __ubuf__ uint32_t* start, __ubuf__ uint32_t* output,
                                                            uint32_t len)
{
    for (uint32_t j = threadIdx.x; j < len; j += 1024) {
        const uint32_t r = ranks[j];
        if (r != UINT32_MAX) {
            output[start[r >> OFFSET_BITS] + (r & OFFSET_MASK)] = records[j];
        }
    }
}
__simt_vf__ __aicore__ LAUNCH_BOUND(1024) inline void PackBucketKeys(__ubuf__ int64_t* ix, __ubuf__ uint16_t* values,
                                                                     __ubuf__ uint8_t* keys, __ubuf__ uint32_t* records,
                                                                     uint32_t n, uint32_t varSize)
{
    for (uint32_t j = threadIdx.x; j < n; j += blockDim.x) {
        const auto raw = static_cast<uint64_t>(ix[j]);
        keys[j] = raw < varSize ? static_cast<uint8_t>(raw >> OFFSET_BITS) : INVALID_BUCKET;
        records[j] = (static_cast<uint32_t>(raw) << OFFSET_BITS) | values[j];
    }
}

enum class InputMode { DIRECT, ASSIGN_RANK, PACK_KEYS };
template <uint32_t Tile, InputMode Mode>
__aicore__ inline void StreamInputs(LocalTensor<uint8_t> bytes, GlobalTensor<int64_t>& indices,
                                    GlobalTensor<uint16_t>& updates, uint32_t first, uint32_t size, uint32_t varSize,
                                    __gm__ uint16_t* dst, __ubuf__ uint32_t* hist, __ubuf__ uint32_t* records,
                                    __ubuf__ uint32_t* ranks, __ubuf__ uint8_t* keys = nullptr)
{
    constexpr uint32_t slotBytes = Tile * (sizeof(int64_t) + sizeof(uint16_t));
    const uint32_t tiles = (size + Tile - 1) / Tile;
    for (uint32_t t = 0; t <= tiles; ++t) {
        if (t < tiles) {
            const auto event = static_cast<event_t>(t % 2);
            if (t >= 2) {
                WaitFlag<HardEvent::V_MTE2>(event);
            }
            const auto slot = (t % 2) * slotBytes;
            const uint32_t len = AscendC::Std::min(Tile, size - t * Tile);
            DataCopyPad(bytes[slot].ReinterpretCast<int64_t>(), indices[first + t * Tile],
                        DataCopyExtParams{1, len * uint32_t(sizeof(int64_t)), 0, 0, 0},
                        DataCopyPadExtParams<int64_t>{});
            DataCopyPad(bytes[slot + Tile * sizeof(int64_t)].ReinterpretCast<uint16_t>(), updates[first + t * Tile],
                        DataCopyExtParams{1, len * uint32_t(sizeof(uint16_t)), 0, 0, 0},
                        DataCopyPadExtParams<uint16_t>{});
            SetFlag<HardEvent::MTE2_V>(event);
        }
        if (t != 0) {
            const uint32_t prev = t - 1, off = prev * Tile, slot = (prev % 2) * slotBytes;
            const auto event = static_cast<event_t>(prev % 2);
            const auto len = AscendC::Std::min(Tile, size - off);
            WaitFlag<HardEvent::MTE2_V>(event);
            auto ix = reinterpret_cast<__ubuf__ int64_t*>(bytes[slot].GetPhyAddr());
            auto values = reinterpret_cast<__ubuf__ uint16_t*>(bytes[slot + Tile * sizeof(int64_t)].GetPhyAddr());
            if constexpr (Mode == InputMode::ASSIGN_RANK) {
                asc_vf_call<AssignRank>(dim3(USED_THREAD1024), ix, values, hist, records + off, ranks + off, len,
                                        varSize);
            } else if constexpr (Mode == InputMode::PACK_KEYS) {
                asc_vf_call<PackBucketKeys>(dim3(USED_THREAD1024), ix, values, keys + off, records + off, len, varSize);
            } else {
                asc_vf_call<ScatterFromUb>(dim3(USED_THREAD1024), dst, ix, values, len, varSize);
            }
            SetFlag<HardEvent::V_MTE2>(event);
        }
    }
    for (uint32_t i = 0; i < AscendC::Std::min(tiles, 2U); ++i) {
        WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>((tiles - 1 - i) % 2));
    }
}

template <uint32_t Chunk>
__aicore__ inline void Produce(LocalTensor<uint8_t> bytes, GlobalTensor<int64_t>& ig, GlobalTensor<uint16_t>& ug,
                               GlobalTensor<uint32_t>& pg, __gm__ uint32_t* directory, uint32_t base, uint32_t cnt,
                               const ScatterElementsV2BucketTilingData& plan, uint32_t buckets)
{
    auto shared = bytes.ReinterpretCast<uint32_t>();
    auto scratch = (__ubuf__ uint32_t*)shared.GetPhyAddr();
    auto records = (__ubuf__ uint32_t*)bytes[plan.recordOffset].GetPhyAddr();
    auto ranks = (__ubuf__ uint32_t*)bytes[plan.auxOffset].GetPhyAddr();
    auto hist = (__ubuf__ uint32_t*)bytes[plan.tempOffset].GetPhyAddr();
    auto start = hist + MAX_BUCKETS;
    const uint32_t chunks = (cnt + Chunk - 1) / Chunk;
    for (uint32_t g = GetBlockIdx(); g < chunks; g += GetBlockNum()) {
        const uint32_t n = AscendC::Std::min(Chunk, cnt - g * Chunk);
        asc_vf_call<ClearHist>(dim3(MAX_BUCKETS), hist);
        StreamInputs<MICRO, InputMode::ASSIGN_RANK>(bytes, ig, ug, base + g * Chunk, n, plan.varSize, nullptr, hist,
                                                    records, ranks);
        asc_vf_call<Prefix>(dim3(LANES), hist, start, directory, g, plan.pitch, buckets);
        asc_vf_call<Group>(dim3(1024), records, ranks, start, scratch, n);
        Fence<HardEvent::V_MTE3>();
        DataCopyPad(pg[g * Chunk], shared, DataCopyExtParams{1, n * 4, 0, 0, 0});
        Fence<HardEvent::MTE3_MTE2>();
    }
}
__simt_vf__ __aicore__ LAUNCH_BOUND(1024) inline void WriteSortedDirectory(__ubuf__ uint8_t* keys,
                                                                           __ubuf__ uint32_t* edges,
                                                                           __gm__ uint32_t* directory, uint32_t n,
                                                                           uint32_t buckets, uint32_t pitch,
                                                                           uint32_t chunk)
{
    const uint32_t lane = threadIdx.x;
    if (lane < MAX_BUCKETS) {
        edges[lane] = 0;
        edges[MAX_BUCKETS + lane] = 0;
    }
    asc_syncthreads();
    for (uint32_t j = lane; j < n; j += blockDim.x) {
        const uint32_t b = keys[j];
        if (b < buckets) {
            if (j == 0 || keys[j - 1] != b) {
                edges[b] = j;
            }
            if (j + 1 == n || keys[j + 1] != b) {
                edges[MAX_BUCKETS + b] = j + 1;
            }
        }
    }
    asc_syncthreads();
    if (lane < buckets) {
        const uint32_t begin = edges[lane];
        asc_stcg(directory + lane * pitch + chunk, (begin << OFFSET_BITS) | (edges[MAX_BUCKETS + lane] - begin));
    }
}

template <uint32_t Chunk>
__aicore__ inline void ProduceSorted(LocalTensor<uint8_t> bytes, GlobalTensor<int64_t>& ig, GlobalTensor<uint16_t>& ug,
                                     GlobalTensor<uint32_t>& pg, __gm__ uint32_t* directory, uint32_t base,
                                     uint32_t cnt, const ScatterElementsV2BucketTilingData& plan, uint32_t buckets)
{
    auto keys = bytes;
    auto records = bytes[plan.recordOffset].ReinterpretCast<uint32_t>();
    // The DMA slots become sort outputs after StreamInputs drains both input events.
    auto sortedKeys = bytes[plan.auxOffset];
    auto sortedRecords = bytes[plan.auxOffset + plan.recordOffset].ReinterpretCast<uint32_t>();
    auto tmp = bytes[plan.tempOffset];
    keys.SetSize(Chunk);
    records.SetSize(Chunk);
    sortedKeys.SetSize(Chunk);
    sortedRecords.SetSize(Chunk);
    tmp.SetSize(plan.ubBytes - plan.tempOffset);
    static constexpr AscendC::SortConfig config{AscendC::SortType::RADIX_SORT, false};
    for (uint32_t g = GetBlockIdx(); g < (cnt + Chunk - 1) / Chunk; g += GetBlockNum()) {
        const uint32_t n = AscendC::Std::min(Chunk, cnt - g * Chunk);
        StreamInputs<MICRO, InputMode::PACK_KEYS>(bytes[plan.auxOffset], ig, ug, base + g * Chunk, n, plan.varSize,
                                                  nullptr, nullptr, (__ubuf__ uint32_t*)records.GetPhyAddr(), nullptr,
                                                  (__ubuf__ uint8_t*)keys.GetPhyAddr());
        PipeBarrier<PIPE_V>();
        AscendC::Sort<uint8_t, uint32_t, false, config>(sortedKeys, sortedRecords, keys, records, tmp, n);
        PipeBarrier<PIPE_V>();
        Fence<HardEvent::V_MTE3>();
        DataCopyPad(pg[g * Chunk], sortedRecords, DataCopyExtParams{1, n * uint32_t(sizeof(uint32_t)), 0, 0, 0});
        asc_vf_call<WriteSortedDirectory>(dim3(1024), (__ubuf__ uint8_t*)sortedKeys.GetPhyAddr(),
                                          (__ubuf__ uint32_t*)tmp.GetPhyAddr(), directory, n, buckets, plan.pitch, g);
        Fence<HardEvent::V_MTE2>();
        Fence<HardEvent::MTE3_MTE2>();
    }
}

template <uint32_t Chunk>
__aicore__ inline void Consume(LocalTensor<uint8_t> bytes, GlobalTensor<uint16_t>& out, __gm__ uint16_t* dst,
                               __gm__ uint32_t* packed, GlobalTensor<uint32_t>& dir, uint32_t cnt, uint32_t pitch,
                               uint32_t buckets, uint32_t varSize)
{
    const uint32_t chunks = (cnt + Chunk - 1) / Chunk;
    auto v = bytes.ReinterpretCast<uint16_t>();
    auto m = bytes[BUCKET * 2].ReinterpretCast<uint32_t>();
    auto uv = (__ubuf__ uint16_t*)v.GetPhyAddr();
    auto um = (__ubuf__ uint32_t*)m.GetPhyAddr();
    for (uint32_t b = GetBlockIdx(); b < buckets; b += GetBlockNum()) {
        const uint32_t first = b * BUCKET, n = AscendC::Std::min(BUCKET, varSize - first);
        DataCopyPad(m, dir[b * pitch], DataCopyExtParams{1, chunks * 4, 0, 0, 0},
                    DataCopyPadExtParams<uint32_t>{false, 0, 0, 0});
        Fence<HardEvent::MTE2_V>();
        asc_vf_call<Count>(dim3(LANES), um, chunks);
        Fence<HardEvent::V_S>();
        DataSyncBarrier<MemDsbT::UB>();
        if (m.GetValue(chunks) < SPARSE_LIMIT) {
            asc_vf_call<Apply<true, Chunk>>(dim3(1024), packed, um, uv, dst + first, chunks);
            Fence<HardEvent::V_MTE2>();
        } else {
            const DataCopyExtParams vd{1, n * 2, 0, 0, 0};
            DataCopyPad(v, out[first], vd, DataCopyPadExtParams<uint16_t>{false, 0, 0, 0});
            Fence<HardEvent::MTE2_V>();
            asc_vf_call<Apply<false, Chunk>>(dim3(1024), packed, um, uv, dst + first, chunks);
            Fence<HardEvent::V_MTE3>();
            DataCopyPad(out[first], v, vd);
            Fence<HardEvent::MTE3_MTE2>();
        }
    }
}
// Every core samples the same immutable positions: either every core enters SyncAll or none does.
// This is only a locality hint. Direct still loads the actual index for every write.
__aicore__ inline bool IsMostlySequential(GlobalTensor<int64_t>& indices, uint32_t count)
{
    constexpr uint32_t samples = 4;
    for (uint32_t j = 0; j < samples; ++j) {
        const uint32_t p = ((count - 2) / (samples - 1)) * j;
        if (static_cast<uint64_t>(indices.GetValue(p + 1)) - static_cast<uint64_t>(indices.GetValue(p)) != 1) {
            return false;
        }
    }
    return true;
}

__simt_vf__ __aicore__ LAUNCH_BOUND(1024) inline void DirectUnaligned(__gm__ uint16_t* dst, __gm__ int64_t* indices,
                                                                      __gm__ uint16_t* src, uint32_t count,
                                                                      uint32_t varSize)
{
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const auto pos = static_cast<uint64_t>(indices[i]);
        if (pos < varSize) {
            dst[static_cast<uint32_t>(pos)] = src[i];
        }
    }
}

template <uint32_t Chunk, bool Sorted>
__aicore__ inline void RunBatches(LocalTensor<uint8_t> bytes, GlobalTensor<int64_t>& ig, GlobalTensor<uint16_t>& ug,
                                  __gm__ uint16_t* dst, GM_ADDR user, const ScatterElementsV2BucketTilingData& plan)
{
    // Keep rows of the bucket-major directory DMA-aligned; both regions share the budget.
    const uint32_t pitch = plan.pitch, count = plan.count, varSize = plan.varSize;
    const uint32_t buckets = (varSize + BUCKET - 1) / BUCKET;
    const uint32_t batch = pitch * Chunk;
    auto packed = reinterpret_cast<__gm__ uint32_t*>(user), dir = packed + batch;
    GlobalTensor<uint16_t> out;
    GlobalTensor<uint32_t> pg, md;
    out.SetGlobalBuffer(dst, varSize);
    pg.SetGlobalBuffer(packed, batch);
    md.SetGlobalBuffer(dir, pitch * buckets);
    for (uint32_t base = 0; base < count; base += batch) {
        const uint32_t cnt = AscendC::Std::min(batch, count - base);
        if constexpr (Sorted) {
            ProduceSorted<Chunk>(bytes, ig, ug, pg, dir, base, cnt, plan, buckets);
        } else {
            Produce<Chunk>(bytes, ig, ug, pg, dir, base, cnt, plan, buckets);
        }
        PipeBarrier<PIPE_ALL>();
        SyncAll();
        Consume<Chunk>(bytes, out, dst, packed, md, cnt, pitch, buckets, varSize);
        if (base + batch < count) {
            PipeBarrier<PIPE_ALL>();
            SyncAll();
        }
    }
}

__aicore__ inline void Run(GM_ADDR output, GM_ADDR idx, GM_ADDR updates, GM_ADDR user,
                           const ScatterElementsV2BucketTilingData& plan)
{
    const uint32_t count = plan.count, varSize = plan.varSize;
    auto dst = reinterpret_cast<__gm__ uint16_t*>(output);
    GlobalTensor<uint16_t> ug;
    GlobalTensor<int64_t> ig;
    ig.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(idx), count);
    const auto alignment = reinterpret_cast<uintptr_t>(updates) | reinterpret_cast<uintptr_t>(idx) |
                           reinterpret_cast<uintptr_t>(output);
    if (alignment % 32 != 0 || user == nullptr) {
        asc_vf_call<DirectUnaligned>(dim3(1024), dst, reinterpret_cast<__gm__ int64_t*>(idx),
                                     reinterpret_cast<__gm__ uint16_t*>(updates), count, varSize);
        return;
    }
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, plan.ubBytes);
    auto bytes = buf.Get<uint8_t>();
    ug.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(updates), count);
    ig.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    ug.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    if (IsMostlySequential(ig, count)) {
        constexpr uint32_t grain = 64;
        const uint32_t grains = (count + grain - 1) / grain;
        const uint32_t perCore = (grains + GetBlockNum() - 1) / GetBlockNum() * grain;
        const uint32_t first = GetBlockIdx() * perCore;
        if (first < count) {
            const uint32_t n = AscendC::Std::min(perCore, count - first);
            if (plan.directTile == DIRECT_TILE) {
                StreamInputs<DIRECT_TILE, InputMode::DIRECT>(bytes, ig, ug, first, n, varSize, dst, nullptr, nullptr,
                                                             nullptr);
            } else {
                StreamInputs<DIRECT_TILE / 2, InputMode::DIRECT>(bytes, ig, ug, first, n, varSize, dst, nullptr,
                                                                 nullptr, nullptr);
            }
        }
        return;
    }
    if (plan.sorted) {
        if (plan.chunk == SORT_CHUNK) {
            RunBatches<SORT_CHUNK, true>(bytes, ig, ug, dst, user, plan);
        } else {
            RunBatches<SMALL_CHUNK, true>(bytes, ig, ug, dst, user, plan);
        }
    } else if (plan.chunk == ATOMIC_CHUNK) {
        RunBatches<ATOMIC_CHUNK, false>(bytes, ig, ug, dst, user, plan);
    } else {
        RunBatches<SMALL_CHUNK, false>(bytes, ig, ug, dst, user, plan);
    }
}
} // namespace ScatterBucket
#endif
} // namespace ScatterElements
#endif // SCATTER_ELEMENTS_V2_BUCKET_H_
