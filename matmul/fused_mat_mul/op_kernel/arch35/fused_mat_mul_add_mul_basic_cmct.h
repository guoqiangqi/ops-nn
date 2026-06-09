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
 * \file fused_mat_mul_add_mul_basic_cmct.h
 * \brief
 */
#pragma once

#include "cmct/block/block_scheduler_policy.h"
#include "cmct/block/block_scheduler_utils.h"
#include "cmct/epilogue/block_epilogue_elementwise.h"
#include "cmct/epilogue/fusion/fusion_add.h"
#include "cmct/epilogue/fusion/fusion_mul.h"
#include "cmct/kernel/kernel_matmul_mix_without_que.h"
#include "cmct/tile/tile_copy.h"
#include "cmct/utils/precision_utils.h"
#include "fused_mat_mul_tiling_data.h"
#include "../../mat_mul_v3/arch35/block_scheduler_aswt.h"

namespace MatmulV3Advanced {
using namespace Cmct;
using namespace Cmct::Gemm;

template <uint64_t OpType, class OutType>
struct AddMulFusionOpSelector;

template <class OutType>
struct AddMulFusionOpSelector<OP_TYPE_ADD, OutType> {
    using type = Block::FusionAdd<typename MmadOutType_t<OutType>::type, OutType>;
};

template <class OutType>
struct AddMulFusionOpSelector<OP_TYPE_MUL, OutType> {
    using type = Block::FusionMul<typename MmadOutType_t<OutType>::type, OutType>;
};

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class A_LAYOUT, class B_LAYOUT, class C_LAYOUT,
          uint64_t FULL_LOAD_MODE = MAT_MUL_NO_FULL_LOAD>
__aicore__ inline void MatMulAddMixWithoutQueActKernel(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR yGM, GM_ADDR workspaceGM,
    const MatMulV3BasicTilingData& matMulTilingData, int64_t batch = 0, GM_ADDR x3GM = nullptr)
{
    using L1TileShape = AscendC::Shape<_0, _0, _0>;
    using L0TileShape = AscendC::Shape<_0, _0, _0>;
    using AType = A_TYPE;
    using BType = B_TYPE;
    using OutType = C_TYPE;
    using MmadOutType = typename MmadOutType_t<OutType>::type;
    using BiasType = BIAS_TYPE;
    using LayoutA = A_LAYOUT;
    using LayoutB = B_LAYOUT;
    using LayoutC = C_LAYOUT;
    using BlockScheduler = BuiltInAswtScheduler<FULL_LOAD_MODE>;
    using DispatchPolicy =
        MatmulMultiBlockWithOutQue<AscendC::Shape<_0, _0, _0, _0>, FULL_LOAD_MODE, OP_TYPE_ADD>;
    using BlockMmad = Block::BlockMmadBuilder<
        AType, LayoutA, BType, LayoutB, MmadOutType, LayoutC, BiasType, LayoutC, L1TileShape, L0TileShape,
        BlockScheduler, DispatchPolicy>;
    using FusionOp = typename AddMulFusionOpSelector<OP_TYPE_ADD, OutType>::type;
    using BlockEpilogue = Block::BlockEpilogueElementwise<L0TileShape, OutType, MmadOutType, FusionOp>;
    using ProblemShape = MatmulShape;
    using MatmulKernel = Kernel::KernelMatmulMixWithoutQue<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;
    Params params = {
        {matMulTilingData.m, matMulTilingData.n, matMulTilingData.k, batch},
        {aGM, bGM, yGM, biasGM},
        {yGM, {x3GM}},
        {&matMulTilingData}};
    MatmulKernel mm;
    mm(params);
}

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class A_LAYOUT, class B_LAYOUT, class C_LAYOUT,
          uint64_t FULL_LOAD_MODE = MAT_MUL_NO_FULL_LOAD>
__aicore__ inline void MatMulMulMixWithoutQueActKernel(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR yGM, GM_ADDR workspaceGM,
    const MatMulV3BasicTilingData& matMulTilingData, int64_t batch = 0, GM_ADDR x3GM = nullptr)
{
    using L1TileShape = AscendC::Shape<_0, _0, _0>;
    using L0TileShape = AscendC::Shape<_0, _0, _0>;
    using AType = A_TYPE;
    using BType = B_TYPE;
    using OutType = C_TYPE;
    using MmadOutType = typename MmadOutType_t<OutType>::type;
    using BiasType = BIAS_TYPE;
    using LayoutA = A_LAYOUT;
    using LayoutB = B_LAYOUT;
    using LayoutC = C_LAYOUT;
    using BlockScheduler = BuiltInAswtScheduler<FULL_LOAD_MODE>;
    using DispatchPolicy =
        MatmulMultiBlockWithOutQue<AscendC::Shape<_0, _0, _0, _0>, FULL_LOAD_MODE, OP_TYPE_MUL>;
    using BlockMmad = Block::BlockMmadBuilder<
        AType, LayoutA, BType, LayoutB, MmadOutType, LayoutC, BiasType, LayoutC, L1TileShape, L0TileShape,
        BlockScheduler, DispatchPolicy>;
    using FusionOp = typename AddMulFusionOpSelector<OP_TYPE_MUL, OutType>::type;
    using BlockEpilogue = Block::BlockEpilogueElementwise<L0TileShape, OutType, MmadOutType, FusionOp>;
    using ProblemShape = MatmulShape;
    using MatmulKernel = Kernel::KernelMatmulMixWithoutQue<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;
    Params params = {
        {matMulTilingData.m, matMulTilingData.n, matMulTilingData.k, batch},
        {aGM, bGM, yGM, biasGM},
        {yGM, {x3GM}},
        {&matMulTilingData}};
    MatmulKernel mm;
    mm(params);
}
} // namespace MatmulV3Advanced