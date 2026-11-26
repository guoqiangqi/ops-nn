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
 * \file gemm_symm_inplaced_basic.h
 * \brief GemmSymmInplaced Blaze kernel: C = alpha * (A_sym @ B) + beta * C, in-place on C.
 *
 * Triangle-fetch symm assembly (Blaze BlockMmadSymm + GemmUniversal symm
 * specialization, MIX 1 AIC : 2 AIV):
 *   - a is the symmetric (..., m, m) matrix; only the fill_mode triangle
 *     ("up"/"low", incl. the diagonal) is read. For the output row-panel
 *     (i, n-chunk) the block walks the reduction axis in block steps: the
 *     physical triangle block holding the logical A(i, q) tile is fetched
 *     once per q. When the logical orientation matches the stored one, an
 *     NZ L1 view feeds L0A directly; otherwise the same L1 bytes feed L0A
 *     through a ZN view (the NZ(X)(r, c) == ZN(X^T)(c, r) fractal duality),
 *     so transposed operands cost no extra GM->L1 fetch and no software
 *     transpose.
 *   - b streams (block, block) reduction tiles of the current n chunk
 *     through the generic nd2nz -> ZN L0B path.
 *   - The fp32 accumulator is fixpiped out with the DUAL_DST_SPLIT_M
 *     distribution and both AIV sub-blocks cooperatively run the
 *     scale-add epilogue over their row halves of C[i, nc].
 *   - The epilogue reads beta * C from C's GM address (cInGm) and writes
 *     alpha * acc + beta * C back to the output address (cGm). The aclnn
 *     layer binds cInGm and cGm to the same device buffer (in-place). Every
 *     staged GM->UB read completes before the UB->GM overwrite, and all
 *     tiles are disjoint, so the aliasing is safe.
 *
 * Tiling contract (enforced by the standalone GemmSymmInplacedTiling): one symmetric
 * square block block = baseM = baseN = mL1 = nL1 with block^2 * 4B <=
 * L0C_SIZE / 2 (single fp32 accumulator slot), one L1 stage's A + B images
 * (2 * block^2 * dtype) fitting an L1 half, L1 double buffering, and a
 * single tail block per axis (no per-core tail splitting).
 */

#pragma once

#include "blaze/epilogue/block/block_epilogue_fmm_with_scale_add.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/block/block_mmad_matmul_symm.h"
#include "blaze/gemm/block/block_scheduler_matmul_symm.h"
#include "blaze/gemm/kernel/kernel_matmul_symm.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "gemm_symm_inplaced_tiling_data.h"

namespace GemmSymmInplacedAdvanced {

// Fixed L1 double buffering: the host tiling sizes the stage images
// (A + B = 2 * block^2 * dtype) to fit an L1 half.
constexpr uint8_t SYMM_L1_STAGES = 2U;

template <typename AElementType, typename BElementType, typename CElementType>
__aicore__ inline void GemmSymmInplacedBlazeKernel(GM_ADDR aGm, GM_ADDR bGm, GM_ADDR cInGm, GM_ADDR cGm,
                                                   GM_ADDR workspaceGm, const GemmSymmInplacedTilingData& tilingData)
{
    using LayoutA = AscendC::Te::NDExtLayoutPtn;
    using LayoutB = AscendC::Te::NDExtLayoutPtn;
    using LayoutC = AscendC::Te::NDExtLayoutPtn;
    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>;
    using DispatchPolicy = Blaze::Gemm::MatmulSymm;
    // (row-panel i, N-chunk nc) grid scheduler: the q loop (the reduction
    // over a's M axis) runs inside the block, so every work item costs the
    // same cube work and stride polling keeps the cores balanced.
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerSymmPanel<ProblemShape>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AElementType, LayoutA, BElementType, LayoutB,
                                                    CElementType, LayoutC, CElementType, LayoutC>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueFmmWithScaleAdd<DispatchPolicy, CElementType>;
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using KernelParams = typename MatmulKernel::Params;

    // The symm tiling contract collapses the block geometry into ONE size
    // (baseM == baseN == mL1 == nL1 == block), consumed as a single `block`
    // param by the block / scheduler layers.
    const uint32_t block = tilingData.block;

    KernelParams params = {
        {tilingData.m, tilingData.n, tilingData.k, tilingData.batch},
        // The block layer reads the symmetric a and the dense b from
        // GM; the triangle orientation (fill_mode "up"/"low") selects
        // which physical block holds each logical A(i, q) tile.
        {aGm, bGm, workspaceGm, tilingData.m, block, SYMM_L1_STAGES, static_cast<uint8_t>(tilingData.fillMode)},
        // x3 == output == C: in-place read of beta * C and overwrite with the result.
        {cInGm, cGm, tilingData.alpha, tilingData.beta},
        // Scheduler params: the single symmetric block (also the
        // epilogue row clamp / N chunk bound); FP32 is not enabled
        // for the 16-bit element types.
        {block, 0}};

    MatmulKernel kernel;
    kernel(params);
}

} // namespace GemmSymmInplacedAdvanced
