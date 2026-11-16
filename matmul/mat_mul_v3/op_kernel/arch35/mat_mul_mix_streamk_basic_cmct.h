/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file mat_mul_mix_streamk_basic_cmct.h
 * \brief ADD/MUL + x3 StreamK entry that dispatches non-FP32 output to the Mix
 *        kernel (cube Fixpipe -> paired AIV UB -> AIV add/mul).
 */
#pragma once

#include "cmct/block/block_scheduler_policy.h"
#include "cmct/block/block_scheduler_utils.h"
#include "cmct/kernel/kernel_matmul_mix_streamk.h"
#include "cmct/epilogue/block_epilogue_streamk_mix_fusion.h"
#include "cmct/utils/common_utils.h"
#include "block_scheduler_streamk.h"

using namespace Cmct;
using namespace Cmct::Gemm;

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class A_LAYOUT, class B_LAYOUT, class C_LAYOUT,
          MatMulL0C2Out MATMUL_L0C2OUT, uint64_t FUSED_OP_TYPE, int8_t INNER_PRECISE = 0>
__aicore__ inline void MatMulMixStreamKActKernel(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR cGM,
                                                 GM_ADDR workspaceGM, const MatMulV3BasicTilingData& tilingData,
                                                 int64_t batch = 1, GM_ADDR x3GM = nullptr, int64_t batchX3 = 1)
{
    using L1TileShape = AscendC::Shape<_0, _0, _0>;
    using L0TileShape = AscendC::Shape<_0, _0, _0>;

    using AType = A_TYPE;
    using BType = B_TYPE;
    using BiasType = BIAS_TYPE;
    using OutType = C_TYPE;
    static_assert(FUSED_OP_TYPE == OP_TYPE_ADD || FUSED_OP_TYPE == OP_TYPE_MUL, "Mix Stream-K only supports Add/Mul");
    static_assert(AscendC::IsSameType<OutType, half>::value || AscendC::IsSameType<OutType, bfloat16_t>::value,
                  "Mix Stream-K requires FP16/BF16 output");

    using LayoutA = A_LAYOUT;
    using LayoutB = B_LAYOUT;
    using LayoutC = C_LAYOUT;

    using BlockScheduler = BuiltInStreamKScheduler;

    using DispatchPolicy = MatmulMultiBlockWithStreamK<MATMUL_L0C2OUT, FUSED_OP_TYPE>;
    using ProblemShape = MatmulShape;
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspaceGM);

    // DP uses shared UB; SK uses FP32 GM partials followed by reduction and fusion.
    using MmOutType = typename Cmct::Gemm::MmOutTypeSelector<INNER_PRECISE, FUSED_OP_TYPE, OutType>::type;
    using BlockMmadMm = Block::BlockMmadBuilder<AType, LayoutA, BType, LayoutB, MmOutType, LayoutC, BiasType, LayoutC,
                                                L1TileShape, L0TileShape, BlockScheduler,
                                                MatmulMixStreamKPolicy<MATMUL_L0C2OUT, FUSED_OP_TYPE>>;
    using BlockEpilogue = Block::BlockEpilogueStreamKMixFusion<OutType, MmOutType, DispatchPolicy>;
    using MatmulKernel = Kernel::KernelMatmulMixStreamK<ProblemShape, BlockMmadMm, BlockEpilogue, BlockScheduler,
                                                        OutType, MmOutType>;
    using Params = typename MatmulKernel::Params;
    Params params = {
        {tilingData.m, tilingData.n, tilingData.k, batch},
        {aGM, bGM, cGM, biasGM, nullptr, userWorkspace},
        {cGM, x3GM, userWorkspace, (x3GM != nullptr && batch > 1 && batchX3 == 1), static_cast<uint64_t>(tilingData.m)},
        {&tilingData}};
    MatmulKernel mm;
    mm(params);
}
