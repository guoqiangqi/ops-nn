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
 * \file lru_cache_v2.h
 * \brief
 */

#ifndef LRU_CACHE_V2_KERNEL_H_
#define LRU_CACHE_V2_KERNEL_H_

#pragma once

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_atomic_functions.h"

namespace Lru {
#ifdef __DAV_FPGA__
constexpr uint32_t THREAD_NUM = 128;
#else
constexpr uint32_t THREAD_NUM = 512;
#endif
constexpr uint32_t THREAD_NUM_LAUNCH_BOUND = 512;

__simt_callee__ __aicore__ inline int64_t LoadIdx(__gm__ int8_t* base, int64_t index, int64_t isInt64)
{
    if (isInt64 != 0) {
        return reinterpret_cast<__gm__ int64_t*>(base)[index];
    }
    return static_cast<int64_t>(reinterpret_cast<__gm__ int32_t*>(base)[index]);
}

__simt_callee__ __aicore__ inline void StoreIdx(__gm__ int8_t* base, int64_t index, int64_t value, int64_t isInt64)
{
    if (isInt64 != 0) {
        reinterpret_cast<__gm__ int64_t*>(base)[index] = value;
    } else {
        reinterpret_cast<__gm__ int32_t*>(base)[index] = static_cast<int32_t>(value);
    }
}

__simt_callee__ __aicore__ inline void CopyBytes(__gm__ int8_t* dst, __gm__ int8_t* src, int64_t bytes)
{
    for (int64_t k = 0; k < bytes; ++k) {
        dst[k] = src[k];
    }
}

__simt_callee__ __aicore__ inline int64_t AtomicFetchAdd(__gm__ int8_t* base, int64_t index, int64_t isInt64)
{
    if (isInt64 != 0) {
        return asc_atomic_add(reinterpret_cast<__gm__ int64_t*>(base) + index, static_cast<int64_t>(1));
    }
    return static_cast<int64_t>(
        asc_atomic_add(reinterpret_cast<__gm__ int32_t*>(base) + index, static_cast<int32_t>(1)));
}

// User workspace layout (after the AscendC system workspace), int64-aligned:
//   ws[0]                        magic                          validates the persistent segment
//   ws[1]                        counter                        call counter (persists across calls)
//   ws[2 ..]                     stamps[setNumber * wayNumber]  recency stamp per slot (PERSISTS)
//   + setNumber * wayNumber      hitCnt[setNumber]              hit occurrences per set (per call)
//   + setNumber                  missCnt[setNumber]             misses per set (per call)
//   + setNumber                  missList[setNumber][wayNumber] first wayNumber misses per set (per call)
//                                                              (index dtype, stored via StoreIdx)
//
// The recency stamps and the call counter form the operator's cross-call
// state, exactly like the reference TBE kernel's time_stamp_wsp. They live
// in the workspace rather than in a tensor so that the operator prototype
// stays identical to the reference. Persistence of the workspace across
// calls is a runtime property (verified for the GE graph mode on Ascend
// 950PR: a fresh workspace is zero-initialised and a repeated RunGraph
// reuses it); the magic word guards the assumption — whenever it does not
// match (first call, a newly allocated workspace, or a different cache
// size) the stamps are reset and the operator degrades to within-call
// recency instead of reading stale words as timestamps.
constexpr int64_t WS_MAGIC = static_cast<int64_t>(0x4C52555632565354LL);

__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM_LAUNCH_BOUND) inline void LruCacheV2Process(
    uint32_t blockId, uint32_t blockNum, int64_t setNumber, int64_t wayNumber, int64_t embeddingDim,
    int64_t embeddingBytes, int64_t indexListLen, int64_t preRouteShift, int64_t isInt64, int64_t dataRows,
    __gm__ int8_t* indexList, __gm__ int8_t* dataRef, __gm__ int8_t* cacheRef, __gm__ int8_t* tagRef,
    __gm__ int8_t* indexOffsetList, __gm__ int8_t* notInCacheIndexList, __gm__ int8_t* notInCacheNumber,
    __gm__ int8_t* isLastCall, __gm__ int64_t* ws)
{
    uint64_t globalThreadId = static_cast<uint64_t>(blockId) * blockDim.x + threadIdx.x;
    uint64_t totalThreadNum = static_cast<uint64_t>(blockNum) * blockDim.x;

    __gm__ int64_t* magic = ws;
    __gm__ int64_t* counter = ws + 1;
    __gm__ int64_t* stamps = ws + 2;
    __gm__ int64_t* hitCnt = stamps + setNumber * wayNumber;
    __gm__ int64_t* missCnt = hitCnt + setNumber;
    __gm__ int8_t* missList = reinterpret_cast<__gm__ int8_t*>(missCnt + setNumber);
    // The cache size is folded into the magic so that a workspace reused for
    // a different tag_num is treated as fresh.
    const int64_t expectedMagic = WS_MAGIC ^ (setNumber * wayNumber);

    // Phase 0: validate the persistent segment and reset the per-call
    // scratch. Every lane reads the magic before anyone writes it; when it
    // does not match, each owning lane zeroes its own sets' stamps. Plain
    // stores are safe: every consumer runs after the barrier below.
    const bool fresh = magic[0] != expectedMagic;
    if (globalThreadId == 0) {
        StoreIdx(notInCacheNumber, 0, 0, isInt64);
    }
    for (int64_t set = 0; set < setNumber; ++set) {
        if (static_cast<uint64_t>(set) % totalThreadNum != globalThreadId) {
            continue;
        }
        if (fresh) {
            for (int64_t way = 0; way < wayNumber; ++way) {
                stamps[set * wayNumber + way] = 0;
            }
        }
        hitCnt[set] = 0;
        missCnt[set] = 0;
    }
    asc_syncthreads();
    // Publish the magic only after every lane finished zeroing, then take
    // this call's number. Flush calls take one too, as in the reference.
    if (globalThreadId == 0) {
        if (fresh) {
            counter[0] = 0;
            magic[0] = expectedMagic;
        }
        asc_atomic_add(counter, static_cast<int64_t>(1));
    }
    asc_syncthreads();
    const int64_t iterateTimestamp = counter[0];

    // Flush only on exactly 1, as in the reference kernel (is_last_call == 1);
    // any other value takes the incremental path below.
    int64_t isLast = LoadIdx(isLastCall, 0, isInt64);
    if (isLast == 1) {
        for (int64_t set = 0; set < setNumber; ++set) {
            if (static_cast<uint64_t>(set) % totalThreadNum != globalThreadId) {
                continue;
            }
            for (int64_t way = 0; way < wayNumber; ++way) {
                int64_t slot = set * wayNumber + way;
                int64_t tagValue = LoadIdx(tagRef, slot, isInt64);
                // Guard: an out-of-range tag would write-back to a foreign data row.
                if (tagValue < 0 || tagValue >= dataRows) {
                    continue;
                }
                CopyBytes(dataRef + tagValue * embeddingBytes, cacheRef + slot * embeddingBytes, embeddingBytes);
            }
        }
        // The reference kernel leaves index_offset_list / not_in_cache_index_list
        // untouched on a flush; define them as 0 so the outputs do not depend
        // on the output buffer's initial content (not_in_cache_number was
        // already zeroed in phase 0).
        for (int64_t i = static_cast<int64_t>(globalThreadId); i < indexListLen;
             i += static_cast<int64_t>(totalThreadNum)) {
            StoreIdx(indexOffsetList, i, 0, isInt64);
            StoreIdx(notInCacheIndexList, i, 0, isInt64);
        }
        return;
    }

    // Phase 1 (classify): every lane scans the whole index list against the
    // INITIAL tag state; no tag is modified here, so an index that missed
    // earlier in this call is still classified as a miss when it repeats.
    // A hit stamps its way with this call's number (so it sorts as the most
    // recent) and counts as ONE cache entry for the exchange bound, repeats
    // included (reference cache_cnt). The owning lane is the only writer of
    // a set's stamps, so no atomics are needed. Every miss is counted; only
    // the first wayNumber per set are recorded (at most wayNumber can ever be
    // exchanged), the rest are reported as overflow in phase 2.
    for (int64_t i = 0; i < indexListLen; ++i) {
        int64_t index = LoadIdx(indexList, i, isInt64);
        // Guard: an out-of-range index would read a foreign data row on load.
        if (index < 0 || index >= dataRows) {
            StoreIdx(indexOffsetList, i, -1, isInt64);
            continue;
        }
        int64_t set = (index >> preRouteShift) % setNumber;
        if (static_cast<uint64_t>(set) % totalThreadNum != globalThreadId) {
            continue;
        }
        int64_t base = set * wayNumber;

        int64_t hitWay = -1;
        for (int64_t way = 0; way < wayNumber; ++way) {
            if (LoadIdx(tagRef, base + way, isInt64) == index) {
                hitWay = way;
                break;
            }
        }

        if (hitWay >= 0) {
            stamps[base + hitWay] = iterateTimestamp;
            hitCnt[set] += 1;
            // Element offset into the flattened cache (reference output).
            StoreIdx(indexOffsetList, i, (base + hitWay) * embeddingDim, isInt64);
            continue;
        }

        StoreIdx(indexOffsetList, i, -1, isInt64);
        int64_t pos = missCnt[set];
        missCnt[set] = pos + 1;
        if (pos < wayNumber) {
            StoreIdx(missList, set * wayNumber + pos, index, isInt64);
        }
    }
    // No barrier between phase 1 and phase 2: both phases use the same
    // set -> lane ownership (set % totalThreadNum), so every lane reads
    // only the stamps / counters / miss list / offsets it wrote itself.
    // The not_in_cache slot counter was zeroed before the first barrier.

    // Phase 2 (exchange): each owning lane replays its sets' miss lists. The
    // exchange bound is (wayNumber - hit occurrences), as in the reference;
    // misses at or beyond it are the set's OVERFLOW: not exchanged, reported
    // through not_in_cache_index_list / not_in_cache_number. The victim for
    // the k-th exchanged miss is the k-th way of the set in (ascending
    // stamp, ties -> HIGHEST way) order — the reference sorts by stamp
    // descending with a stable sort and reads from the end of the list.
    // Repeated argmin with an upward scan and a `<=` comparison selects
    // exactly that way; stamping the chosen way with this call's number
    // (the largest stamp) keeps it from being picked again, so the bound
    // also protects the ways hit in this call.
    for (int64_t set = 0; set < setNumber; ++set) {
        if (static_cast<uint64_t>(set) % totalThreadNum != globalThreadId) {
            continue;
        }
        int64_t base = set * wayNumber;
        int64_t quota = wayNumber - hitCnt[set];
        if (quota < 0) {
            quota = 0;
        }
        int64_t total = missCnt[set];
        int64_t processed = total < quota ? total : quota;
        for (int64_t k = 0; k < processed; ++k) {
            int64_t victimWay = 0;
            int64_t minTime = stamps[base];
            for (int64_t way = 1; way < wayNumber; ++way) {
                int64_t wayTime = stamps[base + way];
                if (wayTime <= minTime) {
                    minTime = wayTime;
                    victimWay = way;
                }
            }
            int64_t victimSlot = base + victimWay;
            stamps[victimSlot] = iterateTimestamp;
            int64_t index = LoadIdx(missList, set * wayNumber + k, isInt64);
            int64_t victimTag = LoadIdx(tagRef, victimSlot, isInt64);

            // Guard: skip write-back if the evicted tag is out of range (never
            // touch a foreign data row); the slot is still reclaimed and reloaded.
            if (victimTag >= 0 && victimTag < dataRows) {
                CopyBytes(dataRef + victimTag * embeddingBytes, cacheRef + victimSlot * embeddingBytes, embeddingBytes);
            }
            // In-place load: data input and data output alias the same storage,
            // so this reads the row as updated by earlier write-backs.
            CopyBytes(cacheRef + victimSlot * embeddingBytes, dataRef + index * embeddingBytes, embeddingBytes);
            StoreIdx(tagRef, victimSlot, index, isInt64);
        }
        if (total <= processed) {
            continue;
        }
        // Overflow report: the misses of this set from the `processed`-th on,
        // in index_list order. They were not recorded (only the first
        // wayNumber misses are), so the list is rescanned: a position is a
        // miss of this set iff phase 1 wrote -1 for it and its index is in
        // range. Slots are allocated with the global atomic, so the order
        // across sets is not deterministic.
        int64_t ordinal = 0;
        for (int64_t i = 0; i < indexListLen; ++i) {
            int64_t index = LoadIdx(indexList, i, isInt64);
            if (index < 0 || index >= dataRows) {
                continue;
            }
            if (((index >> preRouteShift) % setNumber) != set) {
                continue;
            }
            if (LoadIdx(indexOffsetList, i, isInt64) != -1) {
                continue;
            }
            if (ordinal++ < processed) {
                continue;
            }
            int64_t missPos = AtomicFetchAdd(notInCacheNumber, 0, isInt64);
            StoreIdx(notInCacheIndexList, missPos, index, isInt64);
        }
    }
}

__aicore__ inline void LruCacheV2Launch(uint32_t blockId, uint32_t blockNum, int64_t setNumber, int64_t wayNumber,
                                        int64_t embeddingDim, int64_t embeddingBytes, int64_t indexListLen,
                                        int64_t preRouteShift, int64_t isInt64, int64_t dataRows,
                                        __gm__ int8_t* indexList, __gm__ int8_t* dataRef, __gm__ int8_t* cacheRef,
                                        __gm__ int8_t* tagRef, __gm__ int8_t* indexOffsetList,
                                        __gm__ int8_t* notInCacheIndexList, __gm__ int8_t* notInCacheNumber,
                                        __gm__ int8_t* isLastCall, __gm__ int64_t* ws)
{
    asc_vf_call<LruCacheV2Process>(dim3{static_cast<uint32_t>(THREAD_NUM)}, blockId, blockNum, setNumber, wayNumber,
                                   embeddingDim, embeddingBytes, indexListLen, preRouteShift, isInt64, dataRows,
                                   indexList, dataRef, cacheRef, tagRef, indexOffsetList, notInCacheIndexList,
                                   notInCacheNumber, isLastCall, ws);
}

} // namespace Lru

#endif // LRU_CACHE_V2_KERNEL_H_
