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
 * \file mat_mul_mix_basic_cmct.h
 * \brief
 */
#pragma once

#include "cmct/block/block_scheduler_policy.h"
#include "cmct/block/block_scheduler_utils.h"
#include "cmct/epilogue/block_epilogue_gelu.h"
#include "cmct/kernel/kernel_matmul_mix_without_que.h"
#include "block_scheduler_aswt.h"

namespace MatmulV3Advanced {
using namespace Cmct;
using namespace Cmct::Gemm;

template<uint64_t OpType, class OutType>
struct FusionOpSelector;

template<class OutType>
struct FusionOpSelector<OP_TYPE_MUL, OutType> {
    using type = Block::FusionMul<OutType, OutType>;
};

template<class OutType>
struct FusionOpSelector<OP_TYPE_ADD, OutType> {
    using type = Block::FusionAdd<OutType, OutType>;
};

template<class OutType>
struct FusionOpSelector<0, OutType> {
    using type = Block::DefaultFusion<OutType, OutType>;
};

template<uint64_t OpType, class L0TileShape, class OutType, class MmadOutType>
struct BlockEpilogueSelector {
    using FusionOp = typename FusionOpSelector<OpType, MmadOutType>::type;
    using type = Block::BlockEpilogueElementwise<L0TileShape, OutType, MmadOutType, FusionOp>;
};

template<class L0TileShape, class OutType, class MmadOutType>
struct BlockEpilogueSelector<OP_TYPE_GELU_ERF, L0TileShape, OutType, MmadOutType> {
    using FusionOp = Block::FusionGelu<MmadOutType, MmadOutType, Block::GeluApproxiMate::ERF>;
    using type = Block::BlockEpilogueGelu<L0TileShape, OutType, MmadOutType, FusionOp>;
};

template<class L0TileShape, class OutType, class MmadOutType>
struct BlockEpilogueSelector<OP_TYPE_GELU_TANH, L0TileShape, OutType, MmadOutType> {
    using FusionOp = Block::FusionGelu<MmadOutType, MmadOutType, Block::GeluApproxiMate::TANH>;
    using type = Block::BlockEpilogueGelu<L0TileShape, OutType, MmadOutType, FusionOp>;
};

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class A_LAYOUT,
          class B_LAYOUT, class C_LAYOUT, uint64_t FULL_LOAD_MODE = 0, uint64_t FUSED_OP_TYPE = 0,
          class MMAD_OUT_TYPE = C_TYPE>
__aicore__ inline void MatMulMixWithoutQueActKernel(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM,
    GM_ADDR yGM, GM_ADDR x3GM, const MatMulV3BasicTilingData& tilingData, int64_t batch = 0)
{
    using L1TileShape = AscendC::Shape<_0, _0, _0>;
    using L0TileShape = AscendC::Shape<_0, _0, _0>;
    using AType = A_TYPE;
    using BType = B_TYPE;
    using BiasType = BIAS_TYPE;
    using OutType = C_TYPE;
    using MmadOutType = MMAD_OUT_TYPE;
    using LayoutA = A_LAYOUT;
    using LayoutB = B_LAYOUT;
    using LayoutC = C_LAYOUT;
    using LayoutBias = C_LAYOUT;
    static constexpr uint64_t dispatchOpType =
        (FUSED_OP_TYPE == OP_TYPE_GELU_ERF || FUSED_OP_TYPE == OP_TYPE_GELU_TANH) ? OP_TYPE_EMPTY : FUSED_OP_TYPE;

    using BlockScheduler = BuiltInAswtScheduler<FULL_LOAD_MODE>;
    using DispatchPolicy = MatmulMultiBlockWithOutQue<AscendC::Shape<_0, _0, _0, _0>, FULL_LOAD_MODE, dispatchOpType>;
    using BlockMmad = Block::BlockMmadBuilder<
        AType, LayoutA, BType, LayoutB, MmadOutType, LayoutC, BiasType, LayoutBias, L1TileShape, L0TileShape,
        BlockScheduler, DispatchPolicy>;
    using BlockEpilogue = typename BlockEpilogueSelector<FUSED_OP_TYPE, L0TileShape, OutType, MmadOutType>::type;
    using ProblemShape = MatmulShape;
    using MatmulKernel = Kernel::KernelMatmulMixWithoutQue<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;
    Params params = {
        {tilingData.m, tilingData.n, tilingData.k, batch},
        {aGM, bGM, yGM, biasGM},
        {yGM, {x3GM}},
        {&tilingData}};

    MatmulKernel mm;
    mm(params);
}
}
