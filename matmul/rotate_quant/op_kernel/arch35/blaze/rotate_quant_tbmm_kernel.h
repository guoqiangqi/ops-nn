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
 * \file rotate_quant_tbmm_kernel.h
 * \brief Ordinary RotateQuant assembled from the shared TBMM and Fixpipe components.
 */

#pragma once

#include "../rotate_quant_tiling_data.h"
#include "blaze/gemm/kernel/kernel_universal.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/block/block_scheduler_matmul_basic.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/epilogue/block/block_epilogue_rotate_quant.h"
#include "tensor_api/tensor.h"

namespace RotateQuantNS {

template <uint64_t L0COutModel, class X_TYPE, class Y_TYPE, class SCALE_TYPE, class C_LAYOUT>
__aicore__ inline void RotateQuantTbmmKernelImpl(GM_ADDR xGM, GM_ADDR rotGM, GM_ADDR alphaGM, GM_ADDR yGM,
                                                  GM_ADDR scaleGM, GM_ADDR workspaceGM,
                                                  const RotateQuantAptOpt::RotateQuantAptTilingData& tilingData)
{
    static_assert(L0COutModel == Blaze::Gemm::ND_ALIG_1V1_FIXPIPE ||
                  L0COutModel == Blaze::Gemm::ND_ALIG_1V2_FIXPIPE,
                  "RotateQuant requires a single- or dual-AIV Fixpipe output mode");
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t, int64_t>;
    using Layout = asc::te::nd_ext_layout_ptn;
    constexpr bool BATCH_INTERLEAVED = true;
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerMatmulBasic<ProblemShape, 0, false, true,
                                                                         BATCH_INTERLEAVED>;
    using DispatchPolicy = Blaze::Gemm::MatmulMultiBlockFixpipeOpti<
        L0COutModel, 0, Blaze::Gemm::KernelMmadMultiBlockTBMM,
        static_cast<uint64_t>(Blaze::Gemm::NoContiguousType::NON_CONTIGUOUS_TYPE_PERM_X1)>;
    // The Cube output is BF16 even when x and rotation contain FP16 values.
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, X_TYPE, Layout, X_TYPE, Layout,
                                                    bfloat16_t, Layout, X_TYPE, Layout>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueRotateQuant<bfloat16_t, Y_TYPE, SCALE_TYPE>;
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;

    typename MatmulKernel::Params params;
    // Shared rotation folds feature slices into M; independent rotations use batch.
    const int64_t effectiveM = tilingData.B == 1 ?
        static_cast<int64_t>(tilingData.M) * (tilingData.N / tilingData.K) : tilingData.M;
    params.problemShape = {effectiveM, tilingData.K, tilingData.K, tilingData.B, 1};
    params.mmadParams.aGmAddr = xGM;
    params.mmadParams.bGmAddr = rotGM;
    params.mmadParams.oriK = tilingData.K;
    params.mmadParams.mL1 = tilingData.mL1;
    params.mmadParams.nL1 = tilingData.K;
    params.mmadParams.kL1 = tilingData.K;
    params.mmadParams.mL0 = tilingData.baseM;
    params.mmadParams.nL0 = tilingData.K;
    params.mmadParams.kL0 = tilingData.baseK;
    params.mmadParams.l1Stages = 2;
    params.mmadParams.l0cStages = 2;
    params.mmadParams.splitM = L0COutModel == Blaze::Gemm::ND_ALIG_1V2_FIXPIPE;
    params.mmadParams.ubDB = 1;
    params.epiloguePipeline = {tilingData.ubStageCount, BlockEpilogue::WorkspaceBytes(tilingData.mL1)};

    params.epilogueParams = {yGM,
                            scaleGM,
                            {tilingData.M, tilingData.N, tilingData.K, tilingData.B},
                            {},
                            false,
                            tilingData.axis,
                            tilingData.roundMode,
                            tilingData.scaleAlg,
                            tilingData.dstTypeMax,
                            tilingData.invDstTypeMax};
    if (tilingData.hasAlpha == 1) {
        auto alphaLayout = asc::te::make_layout(asc::te::make_shape(1L), asc::te::make_shape(1L));
        auto gmAlpha = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ bfloat16_t*>(alphaGM)), alphaLayout);
        params.epilogueParams.alpha = gmAlpha[0];
        const float alphaValue = AscendC::Cast(params.epilogueParams.alpha);
        params.epilogueParams.needClamp = alphaValue > 0.0f && alphaValue < 1.0f;
    }
    params.schParams.mL1 = tilingData.mL1;
    params.schParams.nL1 = params.schParams.kL1 = tilingData.K;
    // Preserve the Host tile boundaries; neither N nor the final wave is split again.
    params.schParams.mBaseTailSplitCnt = params.schParams.nBaseTailSplitCnt = 1;
    params.schParams.mTailCnt = params.schParams.nTailCnt = 1;

    // This fused path passes its intermediate result directly through UB.
    (void)workspaceGM;
    MatmulKernel kernel;
    kernel(params);
}

template <class X_TYPE, class Y_TYPE, class SCALE_TYPE, class C_LAYOUT>
__aicore__ inline void RotateQuantTbmmKernel(GM_ADDR xGM, GM_ADDR rotGM, GM_ADDR alphaGM, GM_ADDR yGM,
                                              GM_ADDR scaleGM, GM_ADDR workspaceGM,
                                              const RotateQuantAptOpt::RotateQuantAptTilingData& tilingData)
{
    // Host validates this ratio against the MIX kernel type selected by the entry.
    if (tilingData.aivNumRatio == 1) {
        RotateQuantTbmmKernelImpl<Blaze::Gemm::ND_ALIG_1V1_FIXPIPE, X_TYPE, Y_TYPE, SCALE_TYPE, C_LAYOUT>(
            xGM, rotGM, alphaGM, yGM, scaleGM, workspaceGM, tilingData);
    } else if (tilingData.aivNumRatio == 2) {
        RotateQuantTbmmKernelImpl<Blaze::Gemm::ND_ALIG_1V2_FIXPIPE, X_TYPE, Y_TYPE, SCALE_TYPE, C_LAYOUT>(
            xGM, rotGM, alphaGM, yGM, scaleGM, workspaceGM, tilingData);
    }
}

} // namespace RotateQuantNS
