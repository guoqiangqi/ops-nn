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
 * \file fused_mat_mul_sigmoid_blaze.h
 * \brief
 */

#pragma once

#include "../fused_mat_mul_sigmoid_tiling_data.h"
#include "blaze/epilogue/block/block_epilogue_fmm_with_sigmoid.h"
#include "blaze/gemm/block/block_mmad_matmul_fixpipe_opti.h"
#include "blaze/gemm/block/block_scheduler_matmul_basic.h"
#include "blaze/gemm/kernel/kernel_matmul_with_sigmoid.h"
#include "blaze/gemm/policy/sigmoid_policy.h"

namespace FusedMatMulSigmoid {
namespace Arch35 {
template <class ElementType, class BiasType, bool TransA, bool TransB>
__aicore__ inline void FusedMatMulSigmoidBlazeKernel(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR y, GM_ADDR workspace,
                                                     const FusedMatMulSigmoidTilingData& tilingData)
{
    using LayoutA = AscendC::Std::conditional_t<TransA, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>;
    using LayoutB = AscendC::Std::conditional_t<TransB, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>;
    using LayoutC = asc::te::nd_ext_layout_ptn;
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using DispatchPolicy = Blaze::Gemm::MatmulMultiBlockFixpipeOpti<Blaze::Gemm::ND_ALIG_1V2_FIXPIPE, 0,
                                                                    Blaze::Gemm::KernelMmadFmmWithSigmoid>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, ElementType, LayoutA, ElementType, LayoutB, float,
                                                    LayoutC, BiasType, LayoutC>;
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerMatmulBasic<ProblemShape, Blaze::Gemm::NONE_FULL_LOAD_MODE,
                                                                         false, true>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueFmmWithSigmoid<DispatchPolicy, ElementType>;
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    typename MatmulKernel::Params params;
    params.problemShape = {tilingData.m, tilingData.n, tilingData.k, 1};
    params.mmadParams.aGmAddr = x1;
    params.mmadParams.bGmAddr = x2;
    params.mmadParams.biasGmAddr = bias;
    params.mmadParams.workspaceGmAddr = workspace;
    params.mmadParams.oriK = tilingData.k;
    params.mmadParams.mL1 = tilingData.baseM;
    params.mmadParams.nL1 = tilingData.baseN;
    params.mmadParams.kL1 = tilingData.kL1;
    params.mmadParams.mL0 = tilingData.baseM;
    params.mmadParams.nL0 = tilingData.baseN;
    params.mmadParams.kL0 = tilingData.baseK;
    params.mmadParams.l1Stages = tilingData.l1Stages;
    params.mmadParams.l0cStages = tilingData.l0cStages;
    params.mmadParams.splitM = true;
    params.mmadParams.ubDB = 1;
    params.epilogueParams.outputGmAddr = y;
    params.schParams.mL1 = tilingData.baseM;
    params.schParams.nL1 = tilingData.baseN;
    params.schParams.kL1 = tilingData.kL1;
    params.schParams.baseM = tilingData.baseM;
    params.schParams.baseN = tilingData.baseN;
    params.schParams.baseK = tilingData.baseK;
    params.schParams.mTailCnt = 1;
    params.schParams.nTailCnt = 1;
    MatmulKernel kernel;
    kernel(params);
}
} // namespace Arch35
} // namespace FusedMatMulSigmoid
