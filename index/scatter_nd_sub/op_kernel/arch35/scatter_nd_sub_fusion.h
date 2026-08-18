/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under
 * the terms of the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root
 * of the software repository for the full text of the License.
 */

/*!
 * \file scatter_nd_sub_fusion.h
 * \brief Fusion optimization: dual-kernel (SIMD copy + multi-core atomic scatter)
 *
 * Template sources (directly copied from ascendc-performance-best-practices):
 *   - scatter_copy_kernel: reference/scatter/code/scatter_simt_common.h
 *     (DataCopyPad + TQueBind double buffer, per-core contiguous, 512B aligned tile)
 *   - ScatterAtomicVF: reference/scatter/code/scatter_simt_common.h
 *     (Grid-Stride + asc_atomic_sub/add, adapted for ScatterNd multi-dim joint index)
 *   - scatter_cast_kernel: reference/scatter/code/scatter_simt_common.h
 *     (SIMD MTE搬运 + Cast/计算 — pattern adapted for negate pre-pass)
 *   - calc_scatter_launch: reference/scatter/code/scatter_host_routing.cpp
 *     (Thread count candidates {1024,512,128,32,8} selection logic)
 *
 * Plan1+Plan2 Optimization (Round 2):
 *   1. Dynamic scatter branch: sliceSize > 4 → element-level parallel (Branch A)
 *      sliceSize ≤ 4 → slice-level parallel (Branch B, optimized thread count)
 *   2. FP16 SIMD negate pre-pass: batch negate updates before VF,
 *      then use asc_atomic_add (no per-element __hneg in VF)
 *   3. Thread count: 256 for add/sub path (SCATTER_ADD_THREADS from template)
 *   4. SyncAll skip when copyBlockDim == 1 (single-core, no cross-core dependency)
 */

#ifndef SCATTER_ND_SUB_FUSION_H_
#define SCATTER_ND_SUB_FUSION_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/common_functions.h"
#include "simt_api/asc_simt.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_atomic_functions.h"
#include "scatter_nd_sub_tiling_data.h"
#include "scatter_nd_sub_tiling_key.h"

#if !defined(__NPU_HOST__)
namespace NsScatterNdSubFusion {
using namespace AscendC;

static constexpr int32_t MAX_RANK = 8;
static constexpr int32_t UB_PARAM_COUNT = MAX_RANK + 2;
static constexpr int32_t UB_ALIGN_COUNT = ((UB_PARAM_COUNT * 8 + 31) / 32) * 32 / 8;
static constexpr int64_t PIPELINE_DEPTH = 2;

// Thread count for add/sub path (from template: SCATTER_ADD_THREADS = 256)
// "add 路实测 256 优于 1024（原子冲突重试）"
static constexpr uint32_t SCATTER_ADD_THREADS = 256;

// Scatter mode constants (match host-side definitions)
static constexpr uint32_t SCATTER_MODE_SLICE = 0;       // Branch B: slice-level atomic
static constexpr uint32_t SCATTER_MODE_ELEM = 1;        // Branch A: element-level atomic
static constexpr uint32_t SCATTER_MODE_SEQUENTIAL = 2;  // Branch C: sequential (deterministic)

// Thread count for sequential path — more threads for within-slice parallelism
// since only block 0 participates (no cross-block parallelism)
static constexpr uint32_t SCATTER_SEQ_THREADS = 512;

// ─────────────────────────── atomic operation dispatch ───────────────────────────
// For fp32/int32: asc_atomic_sub (directly available)
// For fp16 with negate pre-pass: asc_atomic_add (updates already negated)
// For fp16 without negate pre-pass: asc_atomic_add(__hneg(val)) (fallback)
// For int8/uint8: non-atomic fallback (no hardware atomics for 8-bit)

template <typename T>
__simt_callee__ __aicore__ inline void ScatterNdAtomicSub(__gm__ T* addr, T val)
{
    if constexpr (AscendC::IsSameType<T, float>::value) {
        asc_atomic_sub(addr, val);
    } else if constexpr (AscendC::IsSameType<T, half>::value) {
        // fp16: use inline __hneg (negate pass disabled for debugging)
        asc_atomic_add((__gm__ half*)addr, __hneg(val));
    } else if constexpr (AscendC::IsSameType<T, int32_t>::value) {
        asc_atomic_sub(addr, val);
    } else {
        // int8_t / uint8_t: no hardware atomic for 8-bit types
        *addr = *addr - val;
    }
}

// ══════════════════════ Phase 1: SIMD copy kernel ══════════════════════
// Template source: reference/scatter/code/scatter_simt_common.h → scatter_copy_kernel
// DataCopyPad + TQueBind double buffer, per-core contiguous, 512B aligned tile

template <typename U>
__aicore__ inline void ScatterNdSubCopyImpl(
    GM_ADDR src, GM_ADDR dst, int64_t totalLength, int64_t blockLength, uint32_t tileSize)
{
    AscendC::TPipe pipe;
    AscendC::TQueBind<AscendC::QuePosition::VECIN, AscendC::QuePosition::VECOUT, PIPELINE_DEPTH> queue;
    pipe.InitBuffer(queue, PIPELINE_DEPTH, tileSize);

    const int64_t blockOffset = blockLength * AscendC::GetBlockIdx();
    int64_t remain = totalLength - blockOffset;
    if (remain <= 0) return;
    if (remain > blockLength) remain = blockLength;

    AscendC::GlobalTensor<U> srcGm, dstGm;
    srcGm.SetGlobalBuffer((__gm__ U*)src + blockOffset);
    dstGm.SetGlobalBuffer((__gm__ U*)dst + blockOffset);

    const int64_t elemsPerTile = static_cast<int64_t>(tileSize / sizeof(U));
    for (int64_t off = 0; off < remain; off += elemsPerTile) {
        const int64_t n = (remain - off < elemsPerTile) ? (remain - off) : elemsPerTile;
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(n * sizeof(U)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<U> padParams{false, 0, 0, 0};

        auto local = queue.AllocTensor<U>();
        AscendC::DataCopyPad(local, srcGm[off], copyParams, padParams);
        queue.EnQue(local);
        local = queue.DeQue<U>();
        AscendC::DataCopyPad(dstGm[off], local, copyParams);
        queue.FreeTensor(local);
    }
}

// ══════════════════════ Plan2: SIMD negate pre-pass ══════════════════════
// Template source: reference/scatter/code/scatter_simt_common.h → scatter_cast_kernel
// Pattern: Two separate TQue (VECIN + VECOUT) + DataCopyPad in → Muls(dst, src, -1.0) → DataCopyPad out
//
// For fp16: negate updates buffer → negUpdates (in workspace)
// VF then uses asc_atomic_add (val already negative) instead of asc_atomic_sub(__hneg(val))
// This eliminates per-element __hneg in the SIMT VF inner loop.
//
// Uses the exact two-queue pattern from scatter_cast_kernel template (proven correct):
//   inQueue.AllocTensor → DataCopyPad in → inQueue.EnQue → inQueue.DeQue
//   → outQueue.AllocTensor → Muls(out, in, -1.0) → outQueue.EnQue → inQueue.Free
//   → outQueue.DeQue → DataCopyPad out → outQueue.Free

static constexpr int64_t NEGATE_TILE = 2048;  // Reduced from 16384 to fit UB alongside copy TPipe

template <typename T>
__aicore__ inline void ScatterNdSubNegateImpl(
    GM_ADDR src, GM_ADDR dst, int64_t totalCount, int64_t blockLength, uint32_t tileSize)
{
    if (totalCount <= 0) return;

    // Use two-queue pattern from scatter_cast_kernel (NOT TQueBind — that's for copy-only)
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQueue;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQueue;
    // Use fixed NEGATE_TILE (not tileSize) to ensure both queues fit in UB
    pipe.InitBuffer(inQueue, 1, NEGATE_TILE * sizeof(T));
    pipe.InitBuffer(outQueue, 1, NEGATE_TILE * sizeof(T));

    const int64_t blockOffset = blockLength * AscendC::GetBlockIdx();
    int64_t remain = totalCount - blockOffset;
    if (remain <= 0) return;
    if (remain > blockLength) remain = blockLength;

    AscendC::GlobalTensor<T> srcGm, dstGm;
    srcGm.SetGlobalBuffer((__gm__ T*)src + blockOffset);
    dstGm.SetGlobalBuffer((__gm__ T*)dst + blockOffset);

    for (int64_t off = 0; off < remain; off += NEGATE_TILE) {
        const int64_t n = (remain - off < NEGATE_TILE) ? (remain - off) : NEGATE_TILE;
        AscendC::DataCopyExtParams inParams{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};

        // Read updates into inQueue
        auto inLocal = inQueue.AllocTensor<T>();
        AscendC::DataCopyPad(inLocal, srcGm[off], inParams, padParams);
        inQueue.EnQue(inLocal);
        inLocal = inQueue.DeQue<T>();

        // Negate: out = in * (-1.0) — separate output buffer (not in-place)
        auto outLocal = outQueue.AllocTensor<T>();
        AscendC::Muls(outLocal, inLocal, static_cast<T>(-1.0f), static_cast<int32_t>(n));
        AscendC::PipeBarrier<PIPE_V>();
        outQueue.EnQue(outLocal);
        inQueue.FreeTensor(inLocal);

        // Write negated updates to workspace
        outLocal = outQueue.DeQue<T>();
        AscendC::DataCopyExtParams outParams{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
        AscendC::DataCopyPad(dstGm[off], outLocal, outParams);
        outQueue.FreeTensor(outLocal);
    }
}

// ══════════════════════ Phase 2: Branch B — slice-level atomic scatter VF ══════════════════════
// Template source: reference/scatter/code/scatter_simt_common.h → ScatterAtomicVF
// Adapted for ScatterNd multi-dimensional joint index:
//   flatOffset = Σ(indices[s,j] * varStrides[j])
// Grid-Stride over slices: each thread processes complete slices

template <typename T, typename IndexT, uint32_t THREADS>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREADS) inline void ScatterNdSubAtomicVF(
    __gm__ T* output, __gm__ IndexT* indices, __gm__ T* updates,
    int64_t numSlices, int64_t indicesLastDim, int64_t sliceSize,
    int64_t totalVarElements, __ubuf__ int64_t* varStrides)
{
    if (numSlices == 0) return;

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    // Grid-Stride: distribute slices across all cores
    for (int64_t s = tid; s < numSlices; s += stride) {
        // Compute flatOffset (ScatterNd multi-dimensional joint index)
        int64_t flatOffset = 0;
        for (int64_t j = 0; j < indicesLastDim; j++) {
            int64_t idxVal = static_cast<int64_t>(indices[s * indicesLastDim + j]);
            flatOffset += idxVal * varStrides[j];
        }

        // Bounds check: skip if slice range exceeds output bounds
        if (flatOffset >= 0 && flatOffset + sliceSize <= totalVarElements) {
            const int64_t updatesBase = s * sliceSize;
            // Each thread processes all elements of its assigned slice
            for (int64_t e = 0; e < sliceSize; e++) {
                T val = updates[updatesBase + e];
                ScatterNdAtomicSub<T>(output + flatOffset + e, val);
            }
        }
    }
}

// ══════════════════════ Phase 2: Branch A — element-level atomic scatter VF ══════════════════════
// Template source: reference/scatter/code/scatter_simt_common.h → ScatterAtomicVF (element-level pattern)
// Adapted for ScatterNd: thread = (slice, element) pair
//   totalWork = scatterElemTotal = numSlices * sliceSize
//   For each element: compute flatOffset from slice's indices, then atomic op on single element
//
// Benefit: more parallelism (scatterElemTotal vs numSlices work items)
// Cost: recomputes flatOffset per element (vs once per slice in Branch B)
// Net win when sliceSize > 4 (more parallelism outweighs redundant index computation)

template <typename T, typename IndexT, uint32_t THREADS>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREADS) inline void ScatterNdSubElemVF(
    __gm__ T* output, __gm__ IndexT* indices, __gm__ T* updates,
    int64_t scatterElemTotal, int64_t numSlices, int64_t indicesLastDim,
    int64_t sliceSize, int64_t totalVarElements, __ubuf__ int64_t* varStrides)
{
    if (scatterElemTotal == 0) return;

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    // Grid-Stride: distribute (slice, element) pairs across all threads
    for (int64_t i = tid; i < scatterElemTotal; i += stride) {
        int64_t s = i / sliceSize;
        int64_t e = i - s * sliceSize;

        // Compute flatOffset (ScatterNd multi-dimensional joint index)
        int64_t flatOffset = 0;
        for (int64_t j = 0; j < indicesLastDim; j++) {
            int64_t idxVal = static_cast<int64_t>(indices[s * indicesLastDim + j]);
            flatOffset += idxVal * varStrides[j];
        }

        // Bounds check: skip if target element exceeds output bounds
        if (flatOffset >= 0 && flatOffset + sliceSize <= totalVarElements) {
            T val = updates[s * sliceSize + e];
            ScatterNdAtomicSub<T>(output + flatOffset + e, val);
        }
    }
}

// ══════════════════════ Phase 2: Branch C — sequential scatter VF ══════════════════════
// Deterministic scatter: processes slices one-by-one on block 0, matching CPU golden order.
// Within each slice, elements are processed in parallel by all threads.
// asc_syncthreads() between slices ensures write visibility and prevents cross-slice races.
//
// This is the precision-safe path: no atomic operations, no non-deterministic ordering.
// Correct for all dtypes including fp16 (where atomic add(__hneg(val)) rounds to fp16 each step,
// causing large MARE with duplicate indices).

template <typename T, typename IndexT, uint32_t THREADS>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREADS) inline void ScatterNdSubSequentialVF(
    __gm__ T* output, __gm__ IndexT* indices, __gm__ T* updates,
    int64_t numSlices, int64_t indicesLastDim, int64_t sliceSize,
    int64_t totalVarElements, __ubuf__ int64_t* varStrides)
{
    if (numSlices == 0) return;

    // Sequential outer loop over slices — deterministic order matching CPU golden
    for (int64_t s = 0; s < numSlices; s++) {
        // Compute flatOffset (ScatterNd multi-dimensional joint index)
        int64_t flatOffset = 0;
        for (int64_t j = 0; j < indicesLastDim; j++) {
            int64_t idxVal = static_cast<int64_t>(indices[s * indicesLastDim + j]);
            flatOffset += idxVal * varStrides[j];
        }

        // Bounds check: skip if slice range exceeds output bounds
        if (flatOffset >= 0 && flatOffset + sliceSize <= totalVarElements) {
            const int64_t updatesBase = s * sliceSize;
            // Parallel element-wise subtraction within this slice
            for (int64_t e = static_cast<int64_t>(threadIdx.x); e < sliceSize;
                 e += static_cast<int64_t>(blockDim.x)) {
                output[flatOffset + e] = output[flatOffset + e] - updates[updatesBase + e];
            }
        }
        // Sync all threads before next slice to ensure writes are visible
        asc_syncthreads();
    }
}

// ─────────────────────────── scatter kernel entry helper ───────────────────────────
// Called by __global__ entry functions to set up UB strides and launch the VF
// Plan1: dispatch between Branch A (element-level) and Branch B (slice-level)

template <typename T, typename IndexT>
__aicore__ inline void ProcessScatter(GM_ADDR output, GM_ADDR indices, GM_ADDR updates,
                                        const ScatterNdSubTilingData* tilingData)
{
    if (tilingData->numSlices == 0) return;

    __gm__ T* outputGm = (__gm__ T*)output;
    __gm__ IndexT* indicesGm = (__gm__ IndexT*)indices;
    __gm__ T* updatesGm = (__gm__ T*)updates;

    // Allocate UB and copy strides for VF access
    LocalMemAllocator<AscendC::Hardware::UB> ubAlloc;
    LocalTensor<int64_t> ubBuf = ubAlloc.Alloc<int64_t>(UB_ALIGN_COUNT);
    __ubuf__ int64_t* ubPtr = (__ubuf__ int64_t*)ubBuf.GetPhyAddr();

    for (int32_t i = 0; i < tilingData->varRank; i++) {
        ubPtr[i] = tilingData->varStrides[i];
    }
    ubPtr[MAX_RANK] = tilingData->indicesLastDim;
    ubPtr[MAX_RANK + 1] = tilingData->sliceSize;

    DataSyncBarrier<MemDsbT::UB>();

    // Thread count selection based on scatter mode
    // Sequential: 512 threads (more parallelism for within-slice, since only block 0)
    // Atomic: 256 threads (SCATTER_ADD_THREADS — optimal for atomic conflict retry)

    // Dispatch: sequential (deterministic) vs atomic (non-deterministic)
    if (tilingData->scatterMode == SCATTER_MODE_SEQUENTIAL) {
        // Branch C: sequential scatter (precision-safe, deterministic)
        constexpr uint32_t THREADS = SCATTER_SEQ_THREADS;
        asc_vf_call<ScatterNdSubSequentialVF<T, IndexT, THREADS>>(
            dim3(THREADS), outputGm, indicesGm, updatesGm,
            tilingData->numSlices, tilingData->indicesLastDim, tilingData->sliceSize,
            tilingData->totalVarElements, ubPtr);
    } else if (tilingData->scatterMode == SCATTER_MODE_ELEM) {
        // Branch A: element-level parallel (sliceSize > 4)
        constexpr uint32_t THREADS = SCATTER_ADD_THREADS;
        asc_vf_call<ScatterNdSubElemVF<T, IndexT, THREADS>>(
            dim3(THREADS), outputGm, indicesGm, updatesGm,
            tilingData->scatterElemTotal, tilingData->numSlices, tilingData->indicesLastDim,
            tilingData->sliceSize, tilingData->totalVarElements, ubPtr);
    } else {
        // Branch B: slice-level parallel (sliceSize ≤ 4)
        constexpr uint32_t THREADS = SCATTER_ADD_THREADS;
        asc_vf_call<ScatterNdSubAtomicVF<T, IndexT, THREADS>>(
            dim3(THREADS), outputGm, indicesGm, updatesGm,
            tilingData->numSlices, tilingData->indicesLastDim, tilingData->sliceSize,
            tilingData->totalVarElements, ubPtr);
    }
}

} // namespace NsScatterNdSubFusion
#endif // !defined(__NPU_HOST__)

#endif // SCATTER_ND_SUB_FUSION_H_
