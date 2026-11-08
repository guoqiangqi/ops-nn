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
 * \file rotate_quant_grouped_kernel.h
 * \brief Grouped RotateQuant assembled from the shared GMM and Fixpipe components.
 */

#pragma once

#include "../rotate_quant_tiling_data.h"
#include "blaze/gemm/kernel/kernel_universal.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/block/block_scheduler_grouped_matmul.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/epilogue/block/block_epilogue_rotate_quant.h"
#include "tensor_api/tensor.h"

namespace RotateQuantNS {

template <class X_TYPE, class Y_TYPE, class SCALE_TYPE>
__aicore__ inline void RotateQuantGroupedKernel(GM_ADDR xGM, GM_ADDR rotGM, GM_ADDR alphaGM, GM_ADDR yGM,
                                                GM_ADDR scaleGM, GM_ADDR groupListGM,
                                                const RotateQuantAptOpt::RotateQuantAptTilingData& tilingData)
{
    // Host validates grouped mode and the Ascend950 MIX 1:2 launch profile.
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using Layout = asc::te::nd_ext_layout_ptn;
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerGmmNoQuant;
    using DispatchPolicy = Blaze::Gemm::MatmulMultiBlockFixpipeOpti<Blaze::Gemm::ND_ALIG_1V2_FIXPIPE, 0,
                                                                    Blaze::Gemm::KernelGroupedMmadNoQuant, 0, true>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, X_TYPE, Layout, X_TYPE, Layout, bfloat16_t, Layout,
                                                    X_TYPE, Layout>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueRotateQuant<bfloat16_t, Y_TYPE, SCALE_TYPE>;
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;

    typename MatmulKernel::Params params{};
    // The GMM fusion maps each group from this original shape; its fourth value is rotation segments.
    params.problemShape = {tilingData.M, tilingData.N, tilingData.K, tilingData.B};
    params.mmParams.aGmAddr = xGM;
    params.mmParams.bGmAddr = rotGM;
    params.mmParams.groupListGmAddr = groupListGM;
    params.mmParams.oriK = tilingData.K;
    params.mmParams.mL1 = tilingData.mL1;
    params.mmParams.nL1 = params.mmParams.kL1 = tilingData.K;
    params.mmParams.mL0 = tilingData.baseM;
    params.mmParams.nL0 = tilingData.K;
    params.mmParams.kL0 = tilingData.baseK;
    params.mmParams.l1Stages = params.mmParams.l0cStages = 2;
    params.mmParams.splitM = 1;
    params.mmParams.ubDB = 1;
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

    params.schedulerParams.baseM = tilingData.mL1;
    params.schedulerParams.baseN = tilingData.K;
    params.schedulerParams.mTailCnt = params.schedulerParams.nTailCnt = 1;
    params.schedulerParams.groupType = 0;
    params.schedulerParams.groupNum = tilingData.groupNum;
    params.schedulerParams.initialM = tilingData.B == 1 ? static_cast<int64_t>(tilingData.M) * tilingData.nKRatio :
                                                          tilingData.M;
    params.schedulerParams.singleX = params.schedulerParams.singleWeight = params.schedulerParams.singleY = true;
    params.schedulerParams.transB = false;
    params.schedulerParams.weightNz = false;
    params.schedulerParams.weightElementSize = sizeof(X_TYPE);
    params.schedulerParams.groupListType = tilingData.groupListType;
    params.schedulerParams.matrixView = BlockScheduler::MatrixView::BatchTransposedA;
    params.schedulerParams.splitM = params.mmParams.splitM != 0;

    params.gmmParams.groupNum = tilingData.groupNum;
    params.gmmParams.groupType = 0;
    params.gmmParams.groupListType = tilingData.groupListType;
    params.gmmParams.singleX = params.gmmParams.singleWeight = params.gmmParams.singleY = 1;
    params.gmmParams.hasBias = 0;

    MatmulKernel kernel;
    kernel(params);
}

} // namespace RotateQuantNS
