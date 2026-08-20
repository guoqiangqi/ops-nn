/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file scatter_nd_sub_atomic.h
 * \brief Strategy B: Multi-core atomic scatter + SIMD copy for scatter_nd_sub
 *
 * Adapted from reference/scatter/code/scatter_simt_common.h:
 *   - ScatterAtomicVF -> ScatterNdSubAtomicVF (ScatterNd coordinate decomposition + asc_atomic_sub)
 *   - scatter_copy_kernel -> ScatterCopyLogic (inline __aicore__ helper)
 *
 * Key adaptation (ScatterNd vs ScatterElements):
 *   ScatterElements: i -> (o, j, c) -> dst = o*sVar*inner + ix*inner + c
 *   ScatterNd:       i -> (s, e) -> flatOffset = Sum(indices[s][j] * varStrides[j]), dst = flatOffset + e
 *
 * Atomic operations:
 *   fp32: asc_atomic_sub(__gm__ float*, float)  [verified: device_atomic_functions.h:51]
 *   int32: asc_atomic_sub(__gm__ int32_t*, int32_t)  [verified: device_atomic_functions.h:47]
 *   fp16: asc_atomic_add(__gm__ half*, half) with -v  [verified: asc_fp16.h:295, no scalar sub for half]
 *
 * No asc_syncthreads() or SyncAll() — stream ordering between separate kernels guarantees Phase 1
 * completion before Phase 2 starts.
 */

#ifndef SCATTER_ND_SUB_ATOMIC_H_
#define SCATTER_ND_SUB_ATOMIC_H_

#include "scatter_nd_sub_local_deps.h"
#include "scatter_nd_sub_tiling_data.h"

// Directly copied template: scatter_simt_common.h (from reference/scatter/code/)
// Provides: ScatterToFloat, ScatterFromFloat, ScatterConvert, PIPELINE_DEPTH, SCATTER_CAST_TILE
#include "scatter_simt_common.h"

#if !defined(__NPU_HOST__)

namespace NsScatterNdSub {
using namespace AscendC;
using namespace scatter_ref;

static constexpr uint32_t SCATTER_ND_SUB_THREADS = 256;   // from strategy: threadsPerBlock = 256
static constexpr int32_t ATOMIC_MAX_RANK = 8;
static constexpr int32_t ATOMIC_UB_PARAM_COUNT = ATOMIC_MAX_RANK + 4;   // varStrides[8] + indicesLastDim + sliceSize + totalVarElements + totalUpdates
static constexpr int32_t ATOMIC_UB_ALIGN_COUNT = ((ATOMIC_UB_PARAM_COUNT * 8 + 31) / 32) * 32 / 8;

// ═══════════════════════════════════════════════════════════════════════
// ScatterNdSubAtomicVF: Multi-core atomic scatter subtract
//
// Adapted from scatter_ref::ScatterAtomicVF (scatter_simt_common.h):
//   - Coordinate decomposition replaced with ScatterNd flatOffset computation
//   - fp32/int32: asc_atomic_sub (direct atomic subtract)
//   - fp16: asc_atomic_add(-v) (no scalar asc_atomic_sub for half)
//   - varStrides passed via UB (set up by caller)
//   - No asc_syncthreads() — each thread processes independent (slice, element) pairs
//
// ACC_T = output type (half for fp16, float for fp32, int32_t for int32)
// UPD_T = updates type (same as ACC_T)
// IDX   = indices type (int32_t or int64_t)
// ═══════════════════════════════════════════════════════════════════════
template <typename ACC_T, typename UPD_T, typename IDX, typename COMP_T, uint32_t THREADS>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREADS) inline void ScatterNdSubAtomicVF(
    __gm__ ACC_T* y, __gm__ IDX* indices, __gm__ UPD_T* updates,
    int64_t totalUpdates, __ubuf__ int64_t* ubParams)
{
    const COMP_T tid    = static_cast<COMP_T>(blockIdx.x) * blockDim.x + threadIdx.x;
    const COMP_T stride = static_cast<COMP_T>(blockDim.x) * gridDim.x;
    const COMP_T cTotal = static_cast<COMP_T>(totalUpdates);

    // Read tiling params from UB (written by caller before asc_vf_call)
    const int64_t indicesLastDim  = ubParams[ATOMIC_MAX_RANK];
    const int64_t sliceSize       = ubParams[ATOMIC_MAX_RANK + 1];
    const int64_t totalVarElements = ubParams[ATOMIC_MAX_RANK + 2];
    const COMP_T cSliceSize = static_cast<COMP_T>(sliceSize);
    const COMP_T cIndicesLastDim = static_cast<COMP_T>(indicesLastDim);

    for (COMP_T i = tid; i < cTotal; i += stride) {
        // Decompose: i = s * sliceSize + e
        const COMP_T s = i / cSliceSize;
        const COMP_T e = i - s * cSliceSize;

        // ScatterNd coordinate decomposition: flatOffset = Sum(indices[s][j] * varStrides[j])
        int64_t flatOffset = 0;
        for (int64_t j = 0; j < indicesLastDim; j++) {
            int64_t idxVal = static_cast<int64_t>(indices[s * cIndicesLastDim + j]);
            flatOffset += idxVal * ubParams[j];
        }

        // Out-of-bound check
        if (flatOffset < 0 || flatOffset + static_cast<int64_t>(e) >= totalVarElements) continue;

        const COMP_T dst = static_cast<COMP_T>(flatOffset) + e;
        const ACC_T v = ScatterConvert<ACC_T, UPD_T>(updates[i]);

        // Type-dispatched atomic subtract:
        // fp16: no scalar asc_atomic_sub for half, use add(-v)
        // fp32/int32: direct asc_atomic_sub
        if constexpr (AscendC::IsSameType<ACC_T, half>::value) {
            asc_atomic_add(y + dst, static_cast<half>(-v));
        } else {
            asc_atomic_sub(y + dst, v);
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════
// ScatterNdSubScatterProcess: Set up UB and launch atomic scatter VF
//
// Called from __global__ scatter kernel entry. Sets up varStrides in UB,
// then calls asc_vf_call to launch the atomic VF on all blocks.
// No SyncAll or asc_syncthreads — stream ordering handles inter-kernel sync.
// ═══════════════════════════════════════════════════════════════════════
template <typename ACC_T, typename UPD_T, typename IDX>
__aicore__ inline void ScatterNdSubScatterProcess(
    GM_ADDR y, GM_ADDR indices, GM_ADDR updates, const ScatterNdSubTilingData* tilingData)
{
    __gm__ ACC_T* yGm = (__gm__ ACC_T*)y;
    __gm__ IDX* indicesGm = (__gm__ IDX*)indices;
    __gm__ UPD_T* updatesGm = (__gm__ UPD_T*)updates;

    // Allocate UB and copy tiling params for VF
    LocalMemAllocator<AscendC::Hardware::UB> ubAlloc;
    LocalTensor<int64_t> ubBuf = ubAlloc.Alloc<int64_t>(ATOMIC_UB_ALIGN_COUNT);
    __ubuf__ int64_t* ubPtr = (__ubuf__ int64_t*)ubBuf.GetPhyAddr();

    for (int32_t i = 0; i < tilingData->varRank; i++) {
        ubPtr[i] = tilingData->varStrides[i];
    }
    ubPtr[ATOMIC_MAX_RANK]     = tilingData->indicesLastDim;
    ubPtr[ATOMIC_MAX_RANK + 1] = tilingData->sliceSize;
    ubPtr[ATOMIC_MAX_RANK + 2] = tilingData->totalVarElements;
    ubPtr[ATOMIC_MAX_RANK + 3] = tilingData->totalUpdates;

    DataSyncBarrier<MemDsbT::UB>();

    // Phase 2: Multi-core atomic scatter (no syncthreads, no SyncAll)
    asc_vf_call<ScatterNdSubAtomicVF<ACC_T, UPD_T, IDX, int64_t, SCATTER_ND_SUB_THREADS>>(
        dim3(SCATTER_ND_SUB_THREADS), yGm, indicesGm, updatesGm,
        tilingData->totalUpdates, ubPtr);
}

// ═══════════════════════════════════════════════════════════════════════
// SIMD copy helper (Phase 1)
//
// Logic copied from scatter_ref::scatter_copy_kernel (scatter_simt_common.h).
// Adapted from __global__ to __aicore__ inline so it can be called from
// __global__ entry functions.
//
// Uses TPipe + TQueBind double buffer + DataCopyPad for efficient SIMD copy.
// U = uint16_t (fp16/i8/u8) or uint32_t (fp32/i32) — bitwise copy.
// ═══════════════════════════════════════════════════════════════════════
template <typename U>
__aicore__ inline void ScatterCopyLogic(GM_ADDR src, GM_ADDR dst, int64_t totalLength,
                                          int64_t blockLength, uint32_t tileSize)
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

} // namespace NsScatterNdSub

#endif // !__NPU_HOST__

#endif // SCATTER_ND_SUB_ATOMIC_H_
