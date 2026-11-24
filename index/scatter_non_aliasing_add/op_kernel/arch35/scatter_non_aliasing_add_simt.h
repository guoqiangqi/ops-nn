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
 * \file scatter_non_aliasing_add_simt.h
 * \brief SIMT kernel for scatter_non_aliasing_add
 */

#ifndef SCATTER_NON_ALIASING_ADD_SIMT_H
#define SCATTER_NON_ALIASING_ADD_SIMT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/common_functions.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_warp_functions.h"
#include "scatter_non_aliasing_add_tiling_data.h"
#include "scatter_non_aliasing_add_tiling_key.h"

namespace NsScatterNonAliasingAdd {

using namespace AscendC;

template <typename IDX_T>
static constexpr uint32_t THREADS = (sizeof(IDX_T) == 4) ? 1024 : 512;

constexpr uint32_t MASK_WORD_BITS = 32;
constexpr uint32_t MAX_SIMT_THREADS = 1024;
// Scatter filtering bitmask and per-scatter destination offsets kept in UB.
constexpr uint32_t OFFSET_BUF_WORDS = 8 * 1024;
constexpr uint32_t UPD_BUF_WORDS = 8 * 1024;
// Small scatter counts are cheaper to walk serially than to build/replay a bitmask.
constexpr int64_t SERIAL_SCAN_MAX = 1024;
// updateDataNum <= this uses the ballot mask + single-thread replay path.
constexpr int64_t SMALL_UPD_MAX = 2;
// Small destination spaces: one thread owns a contiguous slot range and scans the
// scatter stream once. Duplicates stay on one thread, so order is preserved.
constexpr int64_t DEST_PARALLEL_MAX = 2048;
constexpr uint32_t IDX_BUF_WORDS = 8 * 1024;   // 32KB index staging buffer for dest-parallel scan
constexpr uint32_t UPD_STAGE_WORDS = 8 * 1024; // 32KB update staging buffer for dest-parallel scan
constexpr uint32_t WARP_SIZE = 32;

static __simt_callee__ inline uint32_t Ctz32(uint32_t value)
{
    uint32_t bit = 0;
    while ((value & 1U) == 0U) {
        value >>= 1U;
        bit++;
    }
    return bit;
}

// Slot = offset / updateDataNum. slotStrides[k] is the full tensor stride pre-divided by
// updateDataNum, so the hot loop needs no integer division.
template <typename IndexT, typename IDX_T>
__simt_callee__ inline IDX_T ComputeScatterSlot(int32_t K, IDX_T i, __gm__ IndexT* indices,
                                                __ubuf__ int64_t* slotStridesUb)
{
    IDX_T slot = 0;
    for (int32_t k = 0; k < K; k++) {
        IDX_T indexVal = static_cast<IDX_T>(indices[i * static_cast<IDX_T>(K) + k]);
        slot += indexVal * static_cast<IDX_T>(slotStridesUb[k]);
    }
    return slot;
}

template <typename T, typename IDX_T>
__simt_callee__ inline void ScatterAddSliceGm(IDX_T offset, IDX_T i, IDX_T updateDataNum, __gm__ T* updates,
                                              __gm__ T* y)
{
    for (IDX_T j = static_cast<IDX_T>(threadIdx.x); j < updateDataNum; j += static_cast<IDX_T>(blockDim.x)) {
        T yVal = y[offset + j];
        T updateVal = updates[i * updateDataNum + j];
        y[offset + j] = yVal + updateVal;
    }
}

template <typename T, typename IDX_T>
__simt_callee__ inline void ScatterAddSliceUb(IDX_T localOffset, IDX_T i, IDX_T updateDataNum, __gm__ T* updates,
                                              __ubuf__ T* yUb)
{
    for (IDX_T j = static_cast<IDX_T>(threadIdx.x); j < updateDataNum; j += static_cast<IDX_T>(blockDim.x)) {
        T yVal = yUb[localOffset + j];
        T updateVal = updates[i * updateDataNum + j];
        yUb[localOffset + j] = yVal + updateVal;
    }
}

template <typename T, typename IDX_T>
__simt_callee__ inline void ScatterAddSliceUbUd(IDX_T localOffset, IDX_T localUpdOffset, IDX_T updateDataNum,
                                                __ubuf__ T* updates, __ubuf__ T* yUb)
{
    for (IDX_T j = static_cast<IDX_T>(threadIdx.x); j < updateDataNum; j += static_cast<IDX_T>(blockDim.x)) {
        T yVal = yUb[localOffset + j];
        T updateVal = updates[localUpdOffset + j];
        yUb[localOffset + j] = yVal + updateVal;
    }
}

template <typename T, typename IndexT, typename IDX_T>
__simt_vf__ __aicore__ __launch_bounds__(THREADS<IDX_T>) inline void OpScatterAddSimtKernel(
    int32_t K, int64_t totalElements, int64_t totalScatters, int64_t updateDataNum, int64_t perCoreElements,
    int32_t useUb, __ubuf__ int64_t* slotStridesUb, __ubuf__ uint32_t* maskUb, __ubuf__ uint32_t* offsetsRaw,
    __gm__ T* xGm, __gm__ IndexT* indices, __gm__ T* updates, __gm__ T* yGm, __ubuf__ T* yUb, __ubuf__ T* updUb)
{
    __ubuf__ IDX_T* offsetsUb = reinterpret_cast<__ubuf__ IDX_T*>(offsetsRaw);
    const IDX_T totalScat = static_cast<IDX_T>(totalScatters);
    const IDX_T updateNum = static_cast<IDX_T>(updateDataNum);
    const IDX_T threadNum = static_cast<IDX_T>(blockDim.x);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);

    // Destination-space ownership: a core only writes its own [coreStart, coreEnd).
    // perCoreElements is a multiple of updateDataNum, so a scatter slice never crosses cores.
    const int64_t coreStart64 = static_cast<int64_t>(blockIdx.x) * perCoreElements;
    const int64_t coreEnd64 = coreStart64 + perCoreElements;
    const int64_t localElems64 = (coreEnd64 > totalElements) ? (totalElements - coreStart64) : perCoreElements;
    if (localElems64 <= 0) {
        return;
    }
    const IDX_T localNum = static_cast<IDX_T>(localElems64);

    // Phase 1: materialize the core's x tile either in UB (fast scatter) or directly in y.
    if (useUb != 0) {
        for (IDX_T idx = static_cast<IDX_T>(threadIdx.x); idx < localNum; idx += threadNum) {
            yUb[idx] = xGm[coreStart64 + idx];
        }
    } else {
        for (IDX_T idx = static_cast<IDX_T>(threadIdx.x); idx < localNum; idx += threadNum) {
            yGm[coreStart64 + idx] = xGm[coreStart64 + idx];
        }
    }
    asc_syncthreads();

    // Phase 2: scatter add. Duplicate indices stay on the same destination lane, which walks
    // scatter indices in ascending order, so the accumulation order is deterministic.
    if (totalScat > 0 && updateNum > 0) {
        if (totalScat <= static_cast<IDX_T>(SERIAL_SCAN_MAX)) {
            for (IDX_T i = 0; i < totalScat; i++) {
                const IDX_T slot = ComputeScatterSlot<IndexT, IDX_T>(K, i, indices, slotStridesUb);
                const int64_t offset = static_cast<int64_t>(slot) * static_cast<int64_t>(updateNum);
                if (offset >= coreStart64 && offset < coreEnd64) {
                    if (useUb != 0) {
                        ScatterAddSliceUb<T, IDX_T>(static_cast<IDX_T>(offset - coreStart64), i, updateNum, updates,
                                                    yUb);
                    } else {
                        ScatterAddSliceGm<T, IDX_T>(static_cast<IDX_T>(offset), i, updateNum, updates, yGm);
                    }
                }
            }
        } else {
            // Each lane owns one mask word (32 scatter indices) per chunk, so mask/offset
            // writes never race. The block then replays the mask in ascending index order:
            // bitmask filtering parallelizes the scan, replay keeps the serial semantics.
            const uint32_t offsetCap = static_cast<uint32_t>(OFFSET_BUF_WORDS * sizeof(uint32_t) / sizeof(IDX_T));
            const IDX_T chunkCap = static_cast<IDX_T>(threadNum) * static_cast<IDX_T>(MASK_WORD_BITS);
            const IDX_T chunkSize = (chunkCap < static_cast<IDX_T>(offsetCap)) ? chunkCap :
                                                                                 static_cast<IDX_T>(offsetCap);
            for (IDX_T chunkStart = 0; chunkStart < totalScat; chunkStart += chunkSize) {
                const IDX_T chunkEnd = (chunkStart + chunkSize < totalScat) ? (chunkStart + chunkSize) : totalScat;
                const bool useUpd = (updUb != nullptr) &&
                                    ((chunkEnd - chunkStart) * updateNum * static_cast<IDX_T>(sizeof(T)) <=
                                     static_cast<IDX_T>(UPD_BUF_WORDS * sizeof(uint32_t)));
                if (useUpd) {
                    const IDX_T updElems = (chunkEnd - chunkStart) * updateNum;
                    const IDX_T updBase = chunkStart * updateNum;
                    for (IDX_T e = static_cast<IDX_T>(threadIdx.x); e < updElems; e += threadNum) {
                        updUb[e] = updates[updBase + e];
                    }
                }
                const IDX_T laneStart = chunkStart + static_cast<IDX_T>(lane) * MASK_WORD_BITS;
                uint32_t mask = 0U;
                for (uint32_t b = 0U; b < MASK_WORD_BITS; b++) {
                    const IDX_T i = laneStart + static_cast<IDX_T>(b);
                    if (i < chunkEnd) {
                        const IDX_T slot = ComputeScatterSlot<IndexT, IDX_T>(K, i, indices, slotStridesUb);
                        const int64_t offset = static_cast<int64_t>(slot) * static_cast<int64_t>(updateNum);
                        if (offset >= coreStart64 && offset < coreEnd64) {
                            mask |= (1U << b);
                            offsetsUb[static_cast<uint32_t>(i - chunkStart)] = static_cast<IDX_T>(offset);
                        }
                    }
                }
                maskUb[lane] = mask;
                asc_syncthreads();

                const IDX_T remain = totalScat - chunkStart;
                const IDX_T chunkRemain = (remain < chunkSize) ? remain : chunkSize;
                const uint32_t wordCount = static_cast<uint32_t>((chunkRemain + MASK_WORD_BITS - 1) / MASK_WORD_BITS);
                // Small update slices only need one warp: replaying the same mask on all
                // warps multiplies the (memory-latency bound) scan by the warp count.
                const bool replayByOneWarp = (updateNum <= static_cast<IDX_T>(32));
                if (!replayByOneWarp || static_cast<uint32_t>(threadIdx.x) < 32U) {
                    for (uint32_t w = 0U; w < wordCount; w++) {
                        uint32_t pending = maskUb[w];
                        while (pending != 0U) {
                            const uint32_t b = Ctz32(pending);
                            const uint32_t local = static_cast<uint32_t>(w) * MASK_WORD_BITS + b;
                            const IDX_T i = chunkStart + static_cast<IDX_T>(local);
                            const int64_t offset = static_cast<int64_t>(offsetsUb[local]);
                            if (offset >= coreStart64 && offset < coreEnd64) {
                                if (useUb != 0) {
                                    if (useUpd) {
                                        ScatterAddSliceUbUd<T, IDX_T>(static_cast<IDX_T>(offset - coreStart64),
                                                                      static_cast<IDX_T>(i - chunkStart) * updateNum,
                                                                      updateNum, updUb, yUb);
                                    } else {
                                        ScatterAddSliceUb<T, IDX_T>(static_cast<IDX_T>(offset - coreStart64), i,
                                                                    updateNum, updates, yUb);
                                    }
                                } else {
                                    ScatterAddSliceGm<T, IDX_T>(static_cast<IDX_T>(offset), i, updateNum, updates, yGm);
                                }
                            }
                            pending &= (pending - 1U);
                        }
                    }
                }
                asc_syncthreads();
            }
        }
    }

    // Phase 3: flush the UB tile back to GM.
    if (useUb != 0) {
        asc_syncthreads();
        for (IDX_T idx = static_cast<IDX_T>(threadIdx.x); idx < localNum; idx += threadNum) {
            yGm[coreStart64 + idx] = yUb[idx];
        }
    }
}

// Single-thread slice add: preserves accumulation order without replicating the
// control loop on every SIMT thread.
template <typename T, typename IDX_T>
__simt_callee__ inline void ScatterAddSliceSerialGm(IDX_T offset, IDX_T i, IDX_T updateDataNum, __gm__ T* updates,
                                                    __gm__ T* y)
{
    for (IDX_T j = 0; j < updateDataNum; j++) {
        y[offset + j] = y[offset + j] + updates[i * updateDataNum + j];
    }
}

template <typename T, typename IDX_T>
__simt_callee__ inline void ScatterAddSliceSerialUb(IDX_T localOffset, IDX_T i, IDX_T updateDataNum, __gm__ T* updates,
                                                    __ubuf__ T* yUb)
{
    for (IDX_T j = 0; j < updateDataNum; j++) {
        yUb[localOffset + j] = yUb[localOffset + j] + updates[i * updateDataNum + j];
    }
}

template <typename T, typename IDX_T>
__simt_callee__ inline void ScatterAddSliceSerialUbUd(IDX_T localOffset, IDX_T localUpdOffset, IDX_T updateDataNum,
                                                      __ubuf__ T* updates, __ubuf__ T* yUb)
{
    for (IDX_T j = 0; j < updateDataNum; j++) {
        yUb[localOffset + j] = yUb[localOffset + j] + updates[localUpdOffset + j];
    }
}

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
// updateDataNum <= SMALL_UPD_MAX: build the core's hit mask with warp ballots and let a
// single thread replay the hits. Duplicates stay on the same thread, so the per-destination
// accumulation order is unchanged.
template <typename T, typename IndexT, typename IDX_T>
__simt_vf__ __aicore__ __launch_bounds__(THREADS<IDX_T>) inline void OpScatterAddSmallUpdSimtKernel(
    int32_t K, int64_t totalElements, int64_t totalScatters, int64_t updateDataNum, int64_t perCoreElements,
    int32_t useUb, __ubuf__ int64_t* slotStridesUb, __ubuf__ uint32_t* maskUb, __ubuf__ uint32_t* offsetsRaw,
    __gm__ T* xGm, __gm__ IndexT* indices, __gm__ T* updates, __gm__ T* yGm, __ubuf__ T* yUb, __ubuf__ T* updUb)
{
    __ubuf__ IDX_T* offsetsUb = reinterpret_cast<__ubuf__ IDX_T*>(offsetsRaw);
    const IDX_T totalScat = static_cast<IDX_T>(totalScatters);
    const IDX_T updateNum = static_cast<IDX_T>(updateDataNum);
    const IDX_T threadNum = static_cast<IDX_T>(blockDim.x);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warpId = lane / WARP_SIZE;
    const uint32_t laneInWarp = lane % WARP_SIZE;
    const uint32_t warpNum = static_cast<uint32_t>(threadNum) / WARP_SIZE;

    const int64_t coreStart64 = static_cast<int64_t>(blockIdx.x) * perCoreElements;
    const int64_t coreEnd64 = coreStart64 + perCoreElements;
    const int64_t localElems64 = (coreEnd64 > totalElements) ? (totalElements - coreStart64) : perCoreElements;
    if (localElems64 <= 0) {
        return;
    }
    const IDX_T localNum = static_cast<IDX_T>(localElems64);

    if (useUb != 0) {
        for (IDX_T idx = static_cast<IDX_T>(threadIdx.x); idx < localNum; idx += threadNum) {
            yUb[idx] = xGm[coreStart64 + idx];
        }
    } else {
        for (IDX_T idx = static_cast<IDX_T>(threadIdx.x); idx < localNum; idx += threadNum) {
            yGm[coreStart64 + idx] = xGm[coreStart64 + idx];
        }
    }
    asc_syncthreads();

    if (totalScat > 0 && updateNum > 0) {
        if (totalScat <= static_cast<IDX_T>(SERIAL_SCAN_MAX)) {
            for (IDX_T i = 0; i < totalScat; i++) {
                const IDX_T slot = ComputeScatterSlot<IndexT, IDX_T>(K, i, indices, slotStridesUb);
                const int64_t offset = static_cast<int64_t>(slot) * static_cast<int64_t>(updateNum);
                if (offset >= coreStart64 && offset < coreEnd64) {
                    if (useUb != 0) {
                        ScatterAddSliceUb<T, IDX_T>(static_cast<IDX_T>(offset - coreStart64), i, updateNum, updates,
                                                    yUb);
                    } else {
                        ScatterAddSliceGm<T, IDX_T>(static_cast<IDX_T>(offset), i, updateNum, updates, yGm);
                    }
                }
            }
        } else {
            const uint32_t offsetCap = static_cast<uint32_t>(OFFSET_BUF_WORDS * sizeof(uint32_t) / sizeof(IDX_T));
            const IDX_T chunkCap = static_cast<IDX_T>(threadNum) * static_cast<IDX_T>(MASK_WORD_BITS);
            const IDX_T chunkSize = (chunkCap < static_cast<IDX_T>(offsetCap)) ? chunkCap :
                                                                                 static_cast<IDX_T>(offsetCap);
            for (IDX_T chunkStart = 0; chunkStart < totalScat; chunkStart += chunkSize) {
                const IDX_T chunkEnd = (chunkStart + chunkSize < totalScat) ? (chunkStart + chunkSize) : totalScat;
                const IDX_T chunkRemain = chunkEnd - chunkStart;
                const bool useUpd = (updUb != nullptr) && (chunkRemain * updateNum * static_cast<IDX_T>(sizeof(T)) <=
                                                           static_cast<IDX_T>(UPD_BUF_WORDS * sizeof(uint32_t)));
                if (useUpd) {
                    const IDX_T updElems = chunkRemain * updateNum;
                    const IDX_T updBase = chunkStart * updateNum;
                    for (IDX_T e = static_cast<IDX_T>(threadIdx.x); e < updElems; e += threadNum) {
                        updUb[e] = updates[updBase + e];
                    }
                }
                const uint32_t wordCount = static_cast<uint32_t>((chunkRemain + MASK_WORD_BITS - 1) / MASK_WORD_BITS);
                for (uint32_t w = warpId; w < wordCount; w += warpNum) {
                    const uint32_t local = w * MASK_WORD_BITS + laneInWarp;
                    uint32_t inRange = 0U;
                    if (local < static_cast<uint32_t>(chunkRemain)) {
                        const IDX_T i = chunkStart + static_cast<IDX_T>(local);
                        const IDX_T slot = ComputeScatterSlot<IndexT, IDX_T>(K, i, indices, slotStridesUb);
                        const int64_t offset = static_cast<int64_t>(slot) * static_cast<int64_t>(updateNum);
                        if (offset >= coreStart64 && offset < coreEnd64) {
                            inRange = 1U;
                            offsetsUb[local] = slot;
                        }
                    }
                    const uint32_t mask = asc_ballot(static_cast<int32_t>(inRange));
                    if (laneInWarp == 0U) {
                        maskUb[w] = mask;
                    }
                }
                asc_syncthreads();

                if (lane == 0U) {
                    for (uint32_t w = 0U; w < wordCount; w++) {
                        uint32_t pending = maskUb[w];
                        while (pending != 0U) {
                            const uint32_t b = Ctz32(pending);
                            const uint32_t local = w * MASK_WORD_BITS + b;
                            const IDX_T i = chunkStart + static_cast<IDX_T>(local);
                            const IDX_T offset = offsetsUb[local] * updateNum;
                            if (useUb != 0) {
                                if (useUpd) {
                                    ScatterAddSliceSerialUbUd<T, IDX_T>(offset - static_cast<IDX_T>(coreStart64),
                                                                        (i - chunkStart) * updateNum, updateNum, updUb,
                                                                        yUb);
                                } else {
                                    ScatterAddSliceSerialUb<T, IDX_T>(offset - static_cast<IDX_T>(coreStart64), i,
                                                                      updateNum, updates, yUb);
                                }
                            } else {
                                ScatterAddSliceSerialGm<T, IDX_T>(offset, i, updateNum, updates, yGm);
                            }
                            pending &= (pending - 1U);
                        }
                    }
                }
                asc_syncthreads();
            }
        }
    }

    if (useUb != 0) {
        asc_syncthreads();
        for (IDX_T idx = static_cast<IDX_T>(threadIdx.x); idx < localNum; idx += threadNum) {
            yGm[coreStart64 + idx] = yUb[idx];
        }
    }
}

#endif // __NPU_ARCH__ == 3510

// Destination-parallel scan: each thread owns a contiguous destination-slot range
// inside this core and walks scatters in ascending order. All threads read the same
// index stream (warp-broadcast friendly), so the serial per-hit replay disappears.
template <typename T, typename IndexT, typename IDX_T>
__simt_vf__ __aicore__ __launch_bounds__(THREADS<IDX_T>) inline void OpScatterDestParallelSimtKernel(
    int32_t K, int64_t totalElements, int64_t totalScatters, int64_t updateDataNum, int64_t perCoreElements,
    int32_t useUb, __ubuf__ int64_t* slotStridesUb, __ubuf__ IndexT* idxUb, __ubuf__ T* updStageUb, __gm__ T* xGm,
    __gm__ IndexT* indices, __gm__ T* updates, __gm__ T* yGm, __ubuf__ T* yUb)
{
    const IDX_T totalScat = static_cast<IDX_T>(totalScatters);
    const IDX_T updateNum = static_cast<IDX_T>(updateDataNum);
    const IDX_T threadNum = static_cast<IDX_T>(blockDim.x);

    const int64_t coreStart64 = static_cast<int64_t>(blockIdx.x) * perCoreElements;
    const int64_t coreEnd64 = coreStart64 + perCoreElements;
    const int64_t localElems64 = (coreEnd64 > totalElements) ? (totalElements - coreStart64) : perCoreElements;
    if (localElems64 <= 0 || updateNum <= 0) {
        return;
    }
    const IDX_T localNum = static_cast<IDX_T>(localElems64);

    if (useUb != 0) {
        for (IDX_T idx = static_cast<IDX_T>(threadIdx.x); idx < localNum; idx += threadNum) {
            yUb[idx] = xGm[coreStart64 + idx];
        }
    } else {
        for (IDX_T idx = static_cast<IDX_T>(threadIdx.x); idx < localNum; idx += threadNum) {
            yGm[coreStart64 + idx] = xGm[coreStart64 + idx];
        }
    }
    asc_syncthreads();

    if (totalScat > 0) {
        const int64_t coreStartSlot = coreStart64 / static_cast<int64_t>(updateNum);
        const int64_t localSlots = localElems64 / static_cast<int64_t>(updateNum);
        const int64_t slotsPerThread = (localSlots + static_cast<int64_t>(threadNum) - 1) /
                                       static_cast<int64_t>(threadNum);
        const int64_t myStartSlot = coreStartSlot + static_cast<int64_t>(threadIdx.x) * slotsPerThread;
        int64_t myEndSlot = myStartSlot + slotsPerThread;
        const int64_t coreEndSlot = coreStartSlot + localSlots;
        if (myEndSlot > coreEndSlot) {
            myEndSlot = coreEndSlot;
        }
        const bool active = (myStartSlot < myEndSlot);
        uint32_t idxChunk = IDX_BUF_WORDS * sizeof(uint32_t) / (sizeof(IndexT) * static_cast<uint32_t>(K));
        const uint32_t updChunk = UPD_STAGE_WORDS * sizeof(uint32_t) / (sizeof(T) * static_cast<uint32_t>(updateNum));
        if (updChunk < idxChunk) {
            idxChunk = updChunk;
        }
        if (idxChunk == 0U) {
            idxChunk = 1U;
        }
        for (IDX_T chunkStart = 0; chunkStart < totalScat; chunkStart += static_cast<IDX_T>(idxChunk)) {
            const IDX_T chunkEnd = (chunkStart + static_cast<IDX_T>(idxChunk) < totalScat) ?
                                       (chunkStart + static_cast<IDX_T>(idxChunk)) :
                                       totalScat;
            const IDX_T chunkScats = chunkEnd - chunkStart;
            const IDX_T elems = chunkScats * static_cast<IDX_T>(K);
            const IDX_T gBase = chunkStart * static_cast<IDX_T>(K);
            for (IDX_T e = static_cast<IDX_T>(threadIdx.x); e < elems; e += threadNum) {
                idxUb[e] = indices[gBase + e];
            }
            const IDX_T updElems = chunkScats * updateNum;
            const IDX_T updBase = chunkStart * updateNum;
            for (IDX_T e = static_cast<IDX_T>(threadIdx.x); e < updElems; e += threadNum) {
                updStageUb[e] = updates[updBase + e];
            }
            asc_syncthreads();
            if (active) {
                for (IDX_T l = 0; l < chunkScats; l++) {
                    IDX_T slot = 0;
                    for (int32_t k = 0; k < K; k++) {
                        slot += static_cast<IDX_T>(idxUb[l * static_cast<IDX_T>(K) + static_cast<IDX_T>(k)]) *
                                static_cast<IDX_T>(slotStridesUb[k]);
                    }
                    const int64_t slot64 = static_cast<int64_t>(slot);
                    if (slot64 >= myStartSlot && slot64 < myEndSlot) {
                        const int64_t offset = slot64 * static_cast<int64_t>(updateNum);
                        const IDX_T i = chunkStart + l;
                        if (useUb != 0) {
                            const IDX_T localOffset = static_cast<IDX_T>(offset - coreStart64);
                            for (IDX_T j = 0; j < updateNum; j++) {
                                yUb[localOffset + j] = yUb[localOffset + j] + updStageUb[l * updateNum + j];
                            }
                        } else {
                            for (IDX_T j = 0; j < updateNum; j++) {
                                yGm[offset + j] = yGm[offset + j] + updStageUb[l * updateNum + j];
                            }
                        }
                    }
                }
            }
            asc_syncthreads();
        }
    }

    if (useUb != 0) {
        asc_syncthreads();
        for (IDX_T idx = static_cast<IDX_T>(threadIdx.x); idx < localNum; idx += threadNum) {
            yGm[coreStart64 + idx] = yUb[idx];
        }
    }
}

__aicore__ static inline bool UseDestParallel(const ScatterNonAliasingAddTilingData& tilingData)
{
    const int64_t maxIndice = (tilingData.updateDataNum > 0) ? (tilingData.totalElements / tilingData.updateDataNum) :
                                                               0;
    return (tilingData.K > 0) && (tilingData.totalScatters > SERIAL_SCAN_MAX) && (tilingData.updateDataNum > 0) &&
           (tilingData.updateDataNum <= 2) && (maxIndice > 0) && (maxIndice <= DEST_PARALLEL_MAX);
}

__aicore__ static inline bool UseInt32Index(const ScatterNonAliasingAddTilingData& tilingData)
{
    if (tilingData.totalElements > static_cast<int64_t>(INT32_MAX) ||
        tilingData.perCoreElements > static_cast<int64_t>(INT32_MAX) ||
        tilingData.totalScatters > static_cast<int64_t>(INT32_MAX) ||
        tilingData.updateDataNum > static_cast<int64_t>(INT32_MAX)) {
        return false;
    }
    if (tilingData.totalScatters > 0) {
        if (tilingData.K > 0 &&
            tilingData.totalScatters > static_cast<int64_t>(INT32_MAX) / static_cast<int64_t>(tilingData.K)) {
            return false;
        }
        if (tilingData.updateDataNum > 0 &&
            tilingData.totalScatters > static_cast<int64_t>(INT32_MAX) / tilingData.updateDataNum) {
            return false;
        }
    }
    return true;
}

template <typename T, typename IndexT>
__aicore__ inline void ScatterDispatch(const ScatterNonAliasingAddTilingData& tilingData,
                                       __ubuf__ int64_t* slotStridesUb, __ubuf__ uint32_t* maskUb,
                                       __ubuf__ uint32_t* offsetsUb, __ubuf__ IndexT* idxUb, __ubuf__ T* updStageUb,
                                       __gm__ T* xGm, __gm__ IndexT* indicesGm, __gm__ T* updatesGm, __gm__ T* yGm,
                                       __ubuf__ T* yUb, __ubuf__ T* updUb)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    const bool smallUpd = (tilingData.updateDataNum > 0) && (tilingData.updateDataNum <= SMALL_UPD_MAX);
#else
    const bool smallUpd = false;
#endif
    const int64_t maxIndice = (tilingData.updateDataNum > 0) ? (tilingData.totalElements / tilingData.updateDataNum) :
                                                               0;
    const bool destParallel = (tilingData.totalScatters > SERIAL_SCAN_MAX) && (tilingData.updateDataNum > 0) &&
                              (tilingData.updateDataNum <= 2) && (maxIndice > 0) && (maxIndice <= DEST_PARALLEL_MAX);
    if (UseInt32Index(tilingData)) {
        if (destParallel) {
            asc_vf_call<OpScatterDestParallelSimtKernel<T, IndexT, int32_t>>(
                dim3(THREADS<int32_t>), tilingData.K, tilingData.totalElements, tilingData.totalScatters,
                tilingData.updateDataNum, tilingData.perCoreElements, tilingData.useUbCache, slotStridesUb, idxUb,
                updStageUb, xGm, indicesGm, updatesGm, yGm, yUb);
        }
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
        else if (smallUpd) {
            asc_vf_call<OpScatterAddSmallUpdSimtKernel<T, IndexT, int32_t>>(
                dim3(THREADS<int32_t>), tilingData.K, tilingData.totalElements, tilingData.totalScatters,
                tilingData.updateDataNum, tilingData.perCoreElements, tilingData.useUbCache, slotStridesUb, maskUb,
                offsetsUb, xGm, indicesGm, updatesGm, yGm, yUb, updUb);
        }
#endif
        else {
            asc_vf_call<OpScatterAddSimtKernel<T, IndexT, int32_t>>(
                dim3(THREADS<int32_t>), tilingData.K, tilingData.totalElements, tilingData.totalScatters,
                tilingData.updateDataNum, tilingData.perCoreElements, tilingData.useUbCache, slotStridesUb, maskUb,
                offsetsUb, xGm, indicesGm, updatesGm, yGm, yUb, updUb);
        }
    } else {
        if (destParallel) {
            asc_vf_call<OpScatterDestParallelSimtKernel<T, IndexT, int64_t>>(
                dim3(THREADS<int64_t>), tilingData.K, tilingData.totalElements, tilingData.totalScatters,
                tilingData.updateDataNum, tilingData.perCoreElements, tilingData.useUbCache, slotStridesUb, idxUb,
                updStageUb, xGm, indicesGm, updatesGm, yGm, yUb);
        }
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
        else if (smallUpd) {
            asc_vf_call<OpScatterAddSmallUpdSimtKernel<T, IndexT, int64_t>>(
                dim3(THREADS<int64_t>), tilingData.K, tilingData.totalElements, tilingData.totalScatters,
                tilingData.updateDataNum, tilingData.perCoreElements, tilingData.useUbCache, slotStridesUb, maskUb,
                offsetsUb, xGm, indicesGm, updatesGm, yGm, yUb, updUb);
        }
#endif
        else {
            asc_vf_call<OpScatterAddSimtKernel<T, IndexT, int64_t>>(
                dim3(THREADS<int64_t>), tilingData.K, tilingData.totalElements, tilingData.totalScatters,
                tilingData.updateDataNum, tilingData.perCoreElements, tilingData.useUbCache, slotStridesUb, maskUb,
                offsetsUb, xGm, indicesGm, updatesGm, yGm, yUb, updUb);
        }
    }
}

template <typename T, typename IndexT>
__aicore__ inline void Process(GM_ADDR x, GM_ADDR indices, GM_ADDR updates, GM_ADDR y, GM_ADDR workspace,
                               const ScatterNonAliasingAddTilingData& tilingData)
{
    if (tilingData.totalElements <= 0) {
        return;
    }
    LocalMemAllocator<AscendC::Hardware::UB> ubAlloc;
    const bool destParallel = UseDestParallel(tilingData);
    // Allocate the 8-byte-aligned index staging buffer first so the int64 index path
    // never lands on a 4-byte-aligned UB address.
    auto idxRaw = ubAlloc.Alloc<uint64_t>(destParallel ? ((IDX_BUF_WORDS + 1U) / 2U) : 1U);
    __ubuf__ IndexT* idxUb = destParallel ? (__ubuf__ IndexT*)idxRaw.GetPhyAddr() : nullptr;
    auto updStageRaw = ubAlloc.Alloc<uint64_t>(destParallel ? ((UPD_STAGE_WORDS + 1U) / 2U) : 1U);
    __ubuf__ T* updStageUb = destParallel ? (__ubuf__ T*)updStageRaw.GetPhyAddr() : nullptr;
    constexpr uint32_t STRIDES_UB_WORDS = MAX_STRIDES * sizeof(int64_t) / sizeof(uint32_t);
    auto slotStridesRaw = ubAlloc.Alloc<uint32_t>(STRIDES_UB_WORDS);
    __ubuf__ int64_t* slotStridesUb = (__ubuf__ int64_t*)slotStridesRaw.GetPhyAddr();
    auto maskRaw = ubAlloc.Alloc<uint32_t>(destParallel ? 1U : MAX_SIMT_THREADS);
    __ubuf__ uint32_t* maskUb = destParallel ? nullptr : (__ubuf__ uint32_t*)maskRaw.GetPhyAddr();
    auto offsetsRaw = ubAlloc.Alloc<uint32_t>(destParallel ? 1U : OFFSET_BUF_WORDS);
    __ubuf__ uint32_t* offsetsUb = destParallel ? nullptr : (__ubuf__ uint32_t*)offsetsRaw.GetPhyAddr();
    const bool useUpdCache = !destParallel && (tilingData.prefetchUpdates != 0) && (tilingData.updateDataNum > 0);
    auto updRaw = ubAlloc.Alloc<uint32_t>(useUpdCache ? UPD_BUF_WORDS : 1);
    __ubuf__ T* updUb = useUpdCache ? (__ubuf__ T*)updRaw.GetPhyAddr() : nullptr;

    const bool useUbCache = (tilingData.useUbCache != 0) && (tilingData.perCoreElements > 0);
    uint32_t tileWords = 1;
    if (useUbCache) {
        tileWords = static_cast<uint32_t>((tilingData.perCoreElements * static_cast<int64_t>(sizeof(T)) + 3) / 4);
    }
    auto tileRaw = ubAlloc.Alloc<uint32_t>(tileWords);
    __ubuf__ T* yUb = useUbCache ? (__ubuf__ T*)tileRaw.GetPhyAddr() : nullptr;

    for (int32_t k = 0; k < MAX_STRIDES; k++) {
        slotStridesUb[k] = (k < tilingData.K && tilingData.updateDataNum > 0) ?
                               (tilingData.strides[k] / tilingData.updateDataNum) :
                               0;
    }
    DataSyncBarrier<MemDsbT::UB>();
    __gm__ T* xGm = (__gm__ T*)x;
    __gm__ IndexT* indicesGm = (__gm__ IndexT*)indices;
    __gm__ T* updatesGm = (__gm__ T*)updates;
    __gm__ T* yGm = (__gm__ T*)y;
    ScatterDispatch<T, IndexT>(tilingData, slotStridesUb, maskUb, offsetsUb, idxUb, updStageUb, xGm, indicesGm,
                               updatesGm, yGm, yUb, updUb);
}

} // namespace NsScatterNonAliasingAdd

#endif
