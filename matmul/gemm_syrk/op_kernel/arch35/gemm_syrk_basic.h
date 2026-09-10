/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * \file gemm_syrk_blaze.h
 * \brief GemmSyrk Blaze kernel: C = alpha * (A @ A^T) + beta * C, in-place on C.
 *
 * Single-fetch syrk assembly (Blaze BlockMmadSyrk + GemmUniversal syrk
 * specialization, MIX 1 AIC : 2 AIV):
 *   - Each A row-block is fetched from GM exactly once per (row-block pair,
 *     k-chunk) with a single nd2nz CopyGM2L1. The NZ arrangement of X(m, k)
 *     is byte-identical to the ZN arrangement of X^T(k, m), so one L1 image
 *     feeds both cube inputs: an NZ view sources L0A (CopyL12L0A) and a ZN
 *     view sources L0B (CopyL12L0B). On the diagonal (i == j) one fetch
 *     literally serves both L0 buffers.
 *   - The kernel iterates the upper triangle only; each processed slot
 *     computes the tile pair {(i, j), (j, i)} from the two shared fetches,
 *     halving the total GM->L1 traffic versus a generic matmul composition.
 *   - The epilogue reads beta * C from C's GM address (cInGm) and writes
 *     alpha * acc + beta * C back to the output address (cGm). The aclnn
 *     layer binds cInGm and cGm to the same device buffer (in-place). Every
 *     staged GM->UB read completes before the UB->GM overwrite, and all
 *     tiles are disjoint, so the aliasing is safe.
 *   - The complete symmetric matrix (upper and lower triangle) is written.
 *
 * Tiling contract (enforced by GemmSyrkAswBasicTiling): nL1 <= baseN
 * (single N-chunk per tile), mTailCnt == nTailCnt == 1, and
 * baseM * baseN * sizeof(float) <= L0C_SIZE / 4 so each of the two fp32
 * accumulator images fixpiped out of the single L0C slot -- the (i, j) ND
 * image and the (j, i) DN-transposed image -- fits half of UB alongside
 * both AIVs' staging.
 */

#pragma once

#include "blaze/epilogue/block/block_epilogue_fmm_with_scale_add.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/block/block_mmad_syrk.h"
#include "blaze/gemm/block/block_scheduler_matmul_basic.h"
#include "blaze/gemm/block/block_scheduler_syrk_triangular.h"
#include "blaze/gemm/kernel/kernel_matmul_syrk.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "gemm_syrk_tiling_data.h"

namespace GemmSyrkAdvanced {

template <typename ElementType>
__aicore__ inline void GemmSyrkBlazeKernel(GM_ADDR aGm, GM_ADDR cInGm, GM_ADDR cGm, GM_ADDR workspaceGm,
                                           const GemmSyrkTilingData& tilingData)
{
    using AccType = float;
    using LayoutA = AscendC::Te::NDExtLayoutPtn;
    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>;
    using DispatchPolicy = Blaze::Gemm::MatmulSyrk<Blaze::Gemm::ND_ALIG_1V2_FIXPIPE, 0>;
    // Compact upper-triangle scheduler: stride polling over triangle-only
    // slots keeps every core busy instead of locking onto column densities.
    using BlockScheduler =
        Blaze::Gemm::Block::BlockSchedulerSyrkTriangular<ProblemShape, Blaze::Gemm::NONE_FULL_LOAD_MODE, false, true>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, ElementType, LayoutA, ElementType, LayoutA, AccType,
                                                    LayoutA, ElementType, LayoutA>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueFmmWithScaleAdd<DispatchPolicy, ElementType>;
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using KernelParams = typename MatmulKernel::Params;

    const auto& batchTiling = tilingData.matMulTilingData;
    const auto& matmulTiling = batchTiling.matMulTilingData;
    // x3/output reuse the UB space after the FP32 accumulator, so accumulator UB ping-pong stays disabled.
    static constexpr bool enable2UB = AscendC::IsSameType<AccType, float>::value;
    static constexpr uint8_t singleUbBuffer = 1U;

    KernelParams params = {
        {matmulTiling.m, matmulTiling.n, matmulTiling.k, batchTiling.batchDimAll},
        // bGmAddr == aGmAddr: the kernel slices both row blocks out of A itself.
        // splitM stays disabled: the two AIV sub-blocks split work by
        // accumulator layout instead -- sub 0 runs the (i, j) epilogue on the
        // ND fixpipe image, sub 1 the (j, i) epilogue on the DN-transposed
        // (nz2dn) image, reading the genuine beta * C[j, i] rows. Neither sub
        // touches the other's GM range, so no cross-sub race exists.
        {aGm, aGm, nullptr, nullptr, workspaceGm, matmulTiling.k, matmulTiling.mL1, matmulTiling.nL1,
         matmulTiling.kL1, matmulTiling.baseM, matmulTiling.baseN, matmulTiling.baseK, matmulTiling.l1BufferNum,
         matmulTiling.l0cDB, 0U, singleUbBuffer},
        // x3 == output == C: in-place read of beta * C and overwrite with the result.
        {cInGm, cGm, tilingData.alpha, tilingData.beta},
        {matmulTiling.mL1, matmulTiling.nL1, matmulTiling.kL1, matmulTiling.baseM, matmulTiling.baseN,
         matmulTiling.baseK, matmulTiling.mTailCnt, matmulTiling.nTailCnt, matmulTiling.mBaseTailSplitCnt,
         matmulTiling.nBaseTailSplitCnt, matmulTiling.mTailMain, matmulTiling.nTailMain, matmulTiling.mmadParam,
         static_cast<uint32_t>(matmulTiling.l2CacheDisable), matmulTiling.sliceM, matmulTiling.srcNdStride,
         matmulTiling.innerBatch}};

    MatmulKernel kernel;
    kernel(params);
}

} // namespace GemmSyrkAdvanced
