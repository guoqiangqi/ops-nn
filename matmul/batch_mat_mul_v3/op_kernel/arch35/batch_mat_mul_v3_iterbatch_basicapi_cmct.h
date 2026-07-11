/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "cmct/block/block_scheduler_policy.h"
#include "cmct/block/block_scheduler_utils.h"
#include "cmct/kernel/kernel_matmul_iterbatch.h"
#include "batch_mat_mul_v3_iterbatch_basicapi_block_scheduler.h"

using namespace Cmct;
using namespace Cmct::Gemm;

template <int8_t InnerPrecise, uint64_t OpType, class CType>
struct IterBatchMmadOutTypeSelector {
    static constexpr bool useFloat =
        (InnerPrecise == 0) && (OpType == OP_TYPE_ADD || OpType == OP_TYPE_MUL);
    using type = AscendC::Std::conditional_t<useFloat, float, CType>;
};

template <MatMulL0C2Out L0C2OutType, class OutType, class InType, class X3Type, uint64_t OpType>
struct BlockEpilogueSelector {
    using type = Block::BlockEpilogueEmpty;
};

template <class OutType, class InType, class X3Type>
struct BlockEpilogueSelector<MatMulL0C2Out::ND_FIXPIPE_1_2, OutType, InType, X3Type, OP_TYPE_EMPTY> {
    using type = Block::BlockEpilogueIterbatch<OutType, InType, Block::DefaultFusion<OutType, InType>>;
};

template <class OutType, class InType, class X3Type>
struct BlockEpilogueSelector<MatMulL0C2Out::ND_FIXPIPE_1_2, OutType, InType, X3Type, OP_TYPE_ADD> {
    using type = Block::BlockEpilogueIterbatch<OutType, InType, Block::FusionAdd<InType, InType, X3Type>>;
};

template <class OutType, class InType, class X3Type>
struct BlockEpilogueSelector<MatMulL0C2Out::ND_FIXPIPE_1_2, OutType, InType, X3Type, OP_TYPE_MUL> {
    using type = Block::BlockEpilogueIterbatch<OutType, InType, Block::FusionMul<InType, InType, X3Type>>;
};

template <class OutType, class InType, class X3Type>
struct BlockEpilogueSelector<MatMulL0C2Out::ND_FIXPIPE_1_2, OutType, InType, X3Type, OP_TYPE_RELU> {
    using type = Block::BlockEpilogueIterbatch<OutType, InType, Block::DefaultFusion<OutType, InType>>;
};

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class A_LAYOUT, class B_LAYOUT, class C_LAYOUT,
          MatMulL0C2Out FIXPIPE_OPT = MatMulL0C2Out::ON_THE_FLY, uint64_t FUSED_OPTYPE = 0,
          int8_t INNER_PRECISE = 1>
__aicore__ inline void BatchMatMulActIterBatchKernel(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR cGM,
                                                     GM_ADDR workspaceGM,
                                                     const BatchMatMulV3IterBatchBasicTilingData& tilingData)
{
    using L1TileShape = AscendC::Shape<_0, _0, _0>;
    using L0TileShape = AscendC::Shape<_0, _0, _0>;
    using AType = A_TYPE;
    using BType = B_TYPE;
    using BiasType = BIAS_TYPE;
    using OutType = C_TYPE;
    using MmadOutType = typename IterBatchMmadOutTypeSelector<INNER_PRECISE, FUSED_OPTYPE, C_TYPE>::type;
    if constexpr (INNER_PRECISE == 0 && (FUSED_OPTYPE == OP_TYPE_ADD || FUSED_OPTYPE == OP_TYPE_MUL)) {
        if (AscendC::GetBlockIdx() == 0) {
            AscendC::printf("[FMM_HP][IterBatch][Enter] op=%llu, fixpipe=%d, m=%llu, n=%llu, k=%llu, b=%llu, mmad_bytes=%u, out_bytes=%u, quant=NoQuant\n",
                   static_cast<unsigned long long>(FUSED_OPTYPE), static_cast<int>(FIXPIPE_OPT),
                   static_cast<unsigned long long>(tilingData.m), static_cast<unsigned long long>(tilingData.n),
                   static_cast<unsigned long long>(tilingData.k), static_cast<unsigned long long>(tilingData.b),
                   static_cast<unsigned>(sizeof(MmadOutType)), static_cast<unsigned>(sizeof(OutType)));
        }
    }
    using LayoutA = A_LAYOUT;
    using LayoutB = B_LAYOUT;
    using LayoutC = C_LAYOUT;
    using BlockScheduler = BuiltInIterBatchScheduler;
    using DispatchPolicy = MatmulIterBatch<FIXPIPE_OPT, AscendC::Shape<_0, _0, _0, _0>, FUSED_OPTYPE>;
    using BlockMmad = Block::BlockMmadBuilder<AType, LayoutA, BType, LayoutB, MmadOutType, LayoutC, BiasType, LayoutC,
                                              L1TileShape, L0TileShape, BlockScheduler, DispatchPolicy>;
    using BlockEpilogue = typename BlockEpilogueSelector<FIXPIPE_OPT, OutType, MmadOutType, C_TYPE, FUSED_OPTYPE>::type;
    using ProblemShape = MatmulShape;
    using MatmulKernel = Kernel::KernelMatMulIterBatch<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;
    Params params = {{tilingData.m, tilingData.n, tilingData.k, tilingData.b},
                     {aGM, bGM, cGM, biasGM},
                     {},
                     {&tilingData}};
    if constexpr (FIXPIPE_OPT == MatMulL0C2Out::ND_FIXPIPE_1_2) {
        if constexpr (FUSED_OPTYPE == OP_TYPE_ADD || FUSED_OPTYPE == OP_TYPE_MUL) {
            params.epilogueParams = {cGM, {workspaceGM}};
        } else {
            params.epilogueParams = {cGM};
        }
    }
    AscendC::TPipe tPipe;
    MatmulKernel mm;
    mm(params);
}
