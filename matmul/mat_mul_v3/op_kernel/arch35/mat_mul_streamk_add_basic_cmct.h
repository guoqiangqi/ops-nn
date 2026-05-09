/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mat_mul_streamk_add_basic_cmct.h
 * \brief StreamK + ADD fusion template function.
 *        Only included by fused_mat_mul.cpp, does not pollute other operators.
 */
#pragma once

#include "cmct/kernel/kernel_matmul_streamk_add.h"

using namespace Cmct;
using namespace Cmct::Gemm;

/**
 * StreamK + ADD fusion template.
 * Uses KernelMatmulStreamKAdd which:
 *   Phase 1 (AIC): matmul with StreamK (DP tiles -> cGM, SK tiles -> workspace)
 *   Phase 2 (AIV-SK): epilogue accumulates K partials -> cGM
 *   Phase 3 (AIV-ALL): all AIV cores do y += x3
 */
template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class A_LAYOUT, class B_LAYOUT, class C_LAYOUT,
          MatMulL0C2Out MATMUL_L0C2OUT, uint64_t FUSED_OP_TYPE = OP_TYPE_ADD>
__aicore__ inline void MatMulStreamKAddActKernel(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM,
    GM_ADDR cGM, GM_ADDR x3GM, GM_ADDR workspaceGM, const MatMulV3BasicTilingData& tilingData)
{
    using L1TileShape = AscendC::Shape<_0, _0, _0>;
    using L0TileShape = AscendC::Shape<_0, _0, _0>;

    using AType = A_TYPE;
    using BType = B_TYPE;
    using BiasType = BIAS_TYPE;
    using OutType = C_TYPE;

    using LayoutA = A_LAYOUT;
    using LayoutB = B_LAYOUT;
    using LayoutC = C_LAYOUT;

    using BlockScheduler = BuiltInStreamKScheduler;

    using DispatchPolicy = MatmulMultiBlockWithStreamK<MATMUL_L0C2OUT, FUSED_OP_TYPE>;

    using BlockMmad = Block::BlockMmadBuilder<
            AType, LayoutA, BType, LayoutB, OutType, LayoutC, BiasType, LayoutC,
            L1TileShape, L0TileShape, BlockScheduler, DispatchPolicy>;

    using FusionOp = Block::DefaultFusion<OutType, OutType>;

    using BlockEpilogue = Block::BlockEpilogueStreamK<float, OutType, DispatchPolicy>;

    using ProblemShape = MatmulShape;

    using MatmulKernel = Kernel::KernelMatmulStreamK<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;
    Params params = {
        {tilingData.m, tilingData.n, tilingData.k, 1}, // shape
        {aGM, bGM, cGM, biasGM, nullptr, workspaceGM}, // gm addr
        {cGM, workspaceGM, x3GM}, // epilogue args: cGM + workspace + x3GM
        {&tilingData}
    };
    MatmulKernel mm;
    mm(params);
}
