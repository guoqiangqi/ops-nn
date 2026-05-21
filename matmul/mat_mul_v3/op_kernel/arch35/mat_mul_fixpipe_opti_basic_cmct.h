/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file mat_mul_fixpipe_basic_cmct.h
 * \brief
 */
#pragma once

#include "cmct/block/block_scheduler_policy.h"
#include "cmct/block/block_scheduler_utils.h"
#include "cmct/kernel/kernel_matmul_mix_fixpipe_opti.h"
#include "cmct/epilogue/block_epilogue_fixpipe.h"
#include "cmct/epilogue/block_epilogue_fixpipe_fusion.h"
#include "cmct/epilogue/fusion/fusion_add.h"
#include "cmct/epilogue/fusion/fusion_mul.h"
#include "cmct/epilogue/fusion/default_fusion_op.h"
#include "block_scheduler_aswt.h"
namespace MatmulV3Advanced {
using namespace Cmct;
using namespace Cmct::Gemm;

namespace FixpipeInternal {
template<uint64_t OpType, class OutType>
struct MmadOutTypeSelector {
    using type = OutType;
};

template<class OutType>
struct MmadOutTypeSelector<OP_TYPE_ADD, OutType> {
    using type = float;
};

template<class OutType>
struct MmadOutTypeSelector<OP_TYPE_MUL, OutType> {
    using type = float;
};

template<uint64_t OpType, class MmadOutType, class OutType>
struct FusionOpSelector {
    using type = Block::DefaultFusion<MmadOutType, MmadOutType>;
};

template<class MmadOutType, class OutType>
struct FusionOpSelector<OP_TYPE_ADD, MmadOutType, OutType> {
    using type = Block::FusionAdd<MmadOutType, MmadOutType, OutType>;
};

template<class MmadOutType, class OutType>
struct FusionOpSelector<OP_TYPE_MUL, MmadOutType, OutType> {
    using type = Block::FusionMul<MmadOutType, MmadOutType, OutType>;
};

template<uint64_t OpType, class L0TileShape, class OutType, class MmadOutType, class DispatchPolicy, class FusionOp>
struct BlockEpilogueSelector {
    using type = Block::BlockEpilogueFixpipe<L0TileShape, OutType, MmadOutType, DispatchPolicy>;
};

template<class L0TileShape, class OutType, class MmadOutType, class DispatchPolicy, class FusionOp>
struct BlockEpilogueSelector<OP_TYPE_ADD, L0TileShape, OutType, MmadOutType, DispatchPolicy, FusionOp> {
    using type = Block::BlockEpilogueFixpipeFusion<L0TileShape, OutType, MmadOutType, DispatchPolicy, FusionOp>;
};

template<class L0TileShape, class OutType, class MmadOutType, class DispatchPolicy, class FusionOp>
struct BlockEpilogueSelector<OP_TYPE_MUL, L0TileShape, OutType, MmadOutType, DispatchPolicy, FusionOp> {
    using type = Block::BlockEpilogueFixpipeFusion<L0TileShape, OutType, MmadOutType, DispatchPolicy, FusionOp>;
};
} // namespace FixpipeInternal

template <
    class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class A_LAYOUT, class B_LAYOUT, class C_LAYOUT,
    uint64_t FULL_LOAD_MODE = 0, uint64_t FUSED_OP_TYPE = 0>
__aicore__ inline void MatMulFixpipeOptiActKernel(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR cGM, GM_ADDR workspaceGM,
    const MatMulV3BasicTilingData& tilingData, int64_t batch = 0, GM_ADDR x3GM = nullptr)
{
    using L1TileShape = AscendC::Shape<_128, _256, _256>;
    using L0TileShape = AscendC::Shape<_128, _256, _64>;

    using AType = A_TYPE;
    using BType = B_TYPE;
    using BiasType = BIAS_TYPE;
    using OutType = C_TYPE;
    using MmadOutType = typename FixpipeInternal::MmadOutTypeSelector<FUSED_OP_TYPE, OutType>::type;

    using LayoutA = A_LAYOUT;
    using LayoutB = B_LAYOUT;
    using LayoutC = C_LAYOUT;

    if (batch > 1 && biasGM != nullptr) {
        return;
    }

    using BlockScheduler = BuiltInAswtScheduler<FULL_LOAD_MODE>;
    using DispatchPolicy = MatmulMultiBlockWithOutQue<AscendC::Shape<_0, _0, _0, _0>, FULL_LOAD_MODE, FUSED_OP_TYPE>;
    using BlockMmad = Block::BlockMmadBuilder<
        AType, LayoutA, BType, LayoutB, MmadOutType, LayoutC, BiasType, LayoutC, L1TileShape, L0TileShape,
        BlockScheduler, DispatchPolicy>;

    using FusionOp = typename FixpipeInternal::FusionOpSelector<FUSED_OP_TYPE, MmadOutType, OutType>::type;
    using BlockEpilogue = typename FixpipeInternal::BlockEpilogueSelector<
        FUSED_OP_TYPE, L0TileShape, OutType, MmadOutType, DispatchPolicy, FusionOp>::type;
    using ProblemShape = MatmulShape;

    using MatmulKernel = Kernel::KernelMatmulMixFixpipeOpti<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler,
                                                            FUSED_OP_TYPE, OutType, FusionOp>;
    using Params = typename MatmulKernel::Params;
    using EpilogueParams = typename BlockEpilogue::Params;

    EpilogueParams epilogueParams;
    epilogueParams.outGmAddr = cGM;
    if constexpr (FUSED_OP_TYPE == OP_TYPE_ADD || FUSED_OP_TYPE == OP_TYPE_MUL) {
        epilogueParams.fusionParams.inputGmAddr = x3GM;
    }

    Params params = {
        {tilingData.m, tilingData.n, tilingData.k, batch},
        {aGM, bGM, cGM, biasGM},
        epilogueParams,
        {&tilingData},
        x3GM};
    MatmulKernel mm;
    mm(params);
}
}
