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
 * \file rotate_quant_blaze.h
 * \brief RotateQuant Blaze integration: maps frozen tiling to Blaze component Params.
 */

#ifndef ROTATE_QUANT_BLAZE_H
#define ROTATE_QUANT_BLAZE_H

#include "kernel_operator.h"
#include "rotate_quant_tiling_data.h"

#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/gemm/block/block_scheduler_matmul_interleaved_batch.h"
#include "blaze/gemm/block/block_mmad_matmul_b_full_load_interleaved_a_fixpipe.h"
#include "blaze/gemm/kernel/kernel_matmul_fixpipe_alternating_aiv.h"
#include "blaze/epilogue/block/block_epilogue_mx_quant_group_clamp.h"

namespace RotateQuantNS {

template <typename T_>
struct RqBlazeType {
    using T = T_;
};

template <class X_TYPE, class Y_TYPE, class SCALE_TYPE, class C_LAYOUT>
__aicore__ inline void RotateQuantBlazeKernel(
    GM_ADDR xGM, GM_ADDR rotGM, GM_ADDR alphaGM, GM_ADDR yGM, GM_ADDR scaleGM, GM_ADDR workspaceGM,
    const RotateQuantAptOpt::RotateQuantAptTilingData& tilingData)
{
    using AType = RqBlazeType<X_TYPE>;
    using BType = RqBlazeType<X_TYPE>;
    using CType = RqBlazeType<bfloat16_t>;
    using BiasType = RqBlazeType<X_TYPE>;
    using OutType = Y_TYPE;
    using ScaleType = SCALE_TYPE;

    using LayoutND = AscendC::Te::NDExtLayoutPtn;
    using LayoutA = LayoutND;
    using LayoutB = LayoutND;
    using LayoutC = LayoutND;
    using LayoutBias = LayoutND;

    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>;

    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerMatmulInterleavedBatch<ProblemShape>;

    using DispatchPolicy = Blaze::Gemm::MatmulRotateQuantBlaze<>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<
        DispatchPolicy, AType, LayoutA, BType, LayoutB, CType, LayoutC, BiasType, LayoutBias>;

    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueMxQuantGroupClamp<bfloat16_t, OutType, ScaleType>;

    using MatmulKernel =
        Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;

    Params params = {};
    params.problemShape = {static_cast<int64_t>(tilingData.M), static_cast<int64_t>(tilingData.N),
                           static_cast<int64_t>(tilingData.K), static_cast<int64_t>(tilingData.B)};
    params.mmadParams.aGmAddr = xGM;
    params.mmadParams.bGmAddr = rotGM;
    params.mmadParams.baseM = tilingData.baseM;
    params.mmadParams.baseN = tilingData.baseN;
    params.mmadParams.baseK = tilingData.baseK;
    params.epilogueParams.outGmAddr = yGM;
    params.epilogueParams.scaleGmAddr = scaleGM;
    params.schParams.mL1 = tilingData.mL1;
    params.schParams.nKRatio = tilingData.nKRatio;
    params.schParams.tailML1 = tilingData.tailML1;
    params.axis = tilingData.axis;
    params.roundMode = tilingData.roundMode;
    params.scaleAlg = tilingData.scaleAlg;
    params.dstTypeMax = tilingData.dstTypeMax;
    params.invDstTypeMax = tilingData.invDstTypeMax;
    params.hasAlpha = tilingData.hasAlpha;
    params.alphaGmAddr = alphaGM;

    MatmulKernel mm;
    mm(params);
}
} // namespace RotateQuantNS
#endif // ROTATE_QUANT_BLAZE_H
