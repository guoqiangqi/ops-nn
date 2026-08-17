/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under
 * the terms of the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root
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
 *
 * Key changes from original single-kernel SIMT implementation:
 *   1. Phase 1: SIMT element-wise copy → SIMD DataCopyPad (scatter_copy_kernel)
 *   2. Phase 2: Remove "if (blockIdx.x != 0) return;" → all cores participate
 *   3. Phase 2: Direct write → atomic sub (fp32/int32) / atomic add+neg (fp16)
 *   4. Phase 2: Remove asc_syncthreads between slices (atomics guarantee consistency)
 *   5. Split into two independent <<<>>> launches (stream ordering guarantees sync)
 *   6. Thread count: int32 indices → 1024, int64 indices → 512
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

namespace NsScatterNdSubFusion {
using namespace AscendC;

static constexpr int32_t MAX_RANK = 8;
static constexpr int32_t UB_PARAM_COUNT = MAX_RANK + 2;
static constexpr int32_t UB_ALIGN_COUNT = ((UB_PARAM_COUNT * 8 + 31) / 32) * 32 / 8;
static constexpr int64_t PIPELINE_DEPTH = 2;

// ─────────────────────────── atomic subtract dispatch ───────────────────────────
// fp32: asc_atomic_sub(__gm__ float*, float)           — directly available
// int32: asc_atomic_sub(__gm__ int32_t*, int32_t)      — directly available
// fp16: asc_atomic_add(__gm__ half*, __hneg(val))      — sub not available for scalar half
// int8/uint8: non-atomic fallback (no hardware atomics for 8-bit; untested dtypes)

template <typename T>
__simt_callee__ __aicore__ inline void ScatterNdAtomicSub(__gm__ T* addr, T val)
{
    if constexpr (AscendC::IsSameType<T, float>::value) {
        asc_atomic_sub(addr, val);
    } else if constexpr (AscendC::IsSameType<T, half>::value) {
        asc_atomic_add((__gm__ half*)addr, __hneg(val));
    } else if constexpr (AscendC::IsSameType<T, int32_t>::value) {
        asc_atomic_sub(addr, val);
    } else {
        // int8_t / uint8_t: no hardware atomic for 8-bit types
        // Non-atomic write — races possible with duplicate indices (untested dtypes)
        *addr = *addr - val;
    }
}

// ══════════════════════ Phase 1: SIMD copy kernel ══════════════════════
// Template source: reference/scatter/code/scatter_simt_common.h → scatter_copy_kernel
// DataCopyPad + TQueBind double buffer, per-core contiguous, 512B aligned tile
// Instantiated by fixed-width integer type: U = uint16_t (fp16) / uint32_t (fp32,i32) / uint8_t (i8,u8)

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

// ══════════════════════ Phase 2: multi-core atomic scatter VF ══════════════════════
// Template source: reference/scatter/code/scatter_simt_common.h → ScatterAtomicVF
// Adapted for ScatterNd multi-dimensional joint index:
//   flatOffset = Σ(indices[s,j] * varStrides[j])  (replaces ScatterElements' (o,j,c) decomposition)
//
// Key changes from original OpScatterNdSubPhase2Scatter:
//   1. Remove "if (blockIdx.x != 0) return;" — all cores participate
//   2. Grid-Stride over slices: tid = blockIdx.x * blockDim.x + threadIdx.x
//   3. Atomic sub instead of direct write (handles duplicate indices safely)
//   4. Remove asc_syncthreads between slices (atomics guarantee consistency)
//   5. Thread count: int32 → 1024, int64 → 512 (compile-time via sizeof(IndexT))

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
    // No asc_syncthreads needed: atomic operations guarantee write consistency
}

// ─────────────────────────── scatter kernel entry helper ───────────────────────────
// Called by __global__ entry functions to set up UB strides and launch the VF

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

    // Thread count: int32 → 1024, int64 → 512 (compile-time via sizeof)
    constexpr uint32_t THREADS = (sizeof(IndexT) == 4) ? 1024 : 512;

    // Launch VF with compile-time thread count
    asc_vf_call<ScatterNdSubAtomicVF<T, IndexT, THREADS>>(
        dim3(THREADS), outputGm, indicesGm, updatesGm,
        tilingData->numSlices, tilingData->indicesLastDim, tilingData->sliceSize,
        tilingData->totalVarElements, ubPtr);
}

} // namespace NsScatterNdSubFusion

#endif // SCATTER_ND_SUB_FUSION_H_
