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
 * \file transpose_quant_batch_mat_mul_mx_cmct.h
 * \brief   hif4/hifp4 via CMCT template (Cmct::Gemm::Kernel::QuantMmBatchMX).
 */
#pragma once

#include "cmct/block/block_scheduler_policy.h"
#include "cmct/block/block_scheduler_utils.h"
#include "cmct/epilogue/block_epilogue_empty.h"
#include "cmct/block/block_mmad_mx.h"
#include "cmct/kernel/kernel_qbmm_mx.h"
#include "cmct/kernel/kernel_tqbmm_mx.h"

using namespace Cmct;
using namespace Cmct::Gemm;

template <class A_TYPE, class B_TYPE, class C_TYPE, class aLayout, class bLayout, class cLayout,
          uint64_t FULL_LOAD_MODE = 0, uint64_t PERM_X1 = 0>
__aicore__ inline void TqbmmMxCmctKernel(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR scale, GM_ADDR bias, GM_ADDR perTokenScale,
                                         GM_ADDR cGM, GM_ADDR workspaceGM, AscendC::TPipe* pipe,
                                         const BatchMatMulV3TilingData& tilingData)
{
    using AType = A_TYPE;
    using BType = B_TYPE;
    using OutType = C_TYPE;
    using BiasType = float;

    using L1TileShape = AscendC::Shape<_0, _0, _0>;
    using L0TileShape = AscendC::Shape<_0, _0, _0>;

    using BlockEpilogue = Block::BlockEpilogueEmpty;
    using ProblemShape = MatmulShape;
    using BlockScheduler = Cmct::Gemm::QuantBatchMatmulV3Scheduler<FULL_LOAD_MODE>;
    using DispatchPolicy = MatmulWithScale<AscendC::Shape<_0, _0, _0, _0>, FULL_LOAD_MODE>;
    using BlockMmad = Block::BlockMmadMx<DispatchPolicy, L1TileShape, L0TileShape, AType, aLayout, BType, bLayout,
                                         OutType, cLayout, BiasType, cLayout, void>;
    using TbmmKernel = TqbmmMxCmct::QuantMmBatchMX<BlockMmad, FULL_LOAD_MODE>;
    using Params = typename TbmmKernel::Params;
    using QBMMTiling = typename TbmmKernel::QBMMTiling;

    const auto& tCubeTiling = tilingData.matMulTilingData.tCubeTiling;

    uint64_t scaleKL1 = tilingData.kL1;

    QBMMTiling qbmmParams{
        tilingData.aBatchDim0, tilingData.aBatchDim1, tilingData.aBatchDim2, tilingData.aBatchDim3,
        tilingData.bBatchDim0, tilingData.bBatchDim1, tilingData.bBatchDim2, tilingData.bBatchDim3,
        tilingData.cBatchDim0, tilingData.cBatchDim1, tilingData.cBatchDim2, tilingData.cBatchDim3,
        0UL,
        static_cast<uint32_t>(tCubeTiling.baseM), static_cast<uint32_t>(tCubeTiling.baseN),
        static_cast<uint32_t>(tCubeTiling.baseK), static_cast<uint32_t>(tCubeTiling.isBias),
        static_cast<uint32_t>(tCubeTiling.dbL0C)};

    Params params = {
        {tCubeTiling.M, tCubeTiling.N, tCubeTiling.Ka, tilingData.cBatchDimAll},
        {aGM, bGM, cGM, bias, perTokenScale, scale},
        {tilingData.kL1, scaleKL1, tilingData.l1BufferNum},
        {static_cast<int64_t>(tCubeTiling.baseM), static_cast<int64_t>(tCubeTiling.baseN),
         tilingData.matMulTilingData.mTailCnt, tilingData.matMulTilingData.nTailCnt,
         tilingData.matMulTilingData.mBaseTailSplitCnt, tilingData.matMulTilingData.nBaseTailSplitCnt,
         tilingData.matMulTilingData.mTailMain, tilingData.matMulTilingData.nTailMain},
        qbmmParams};
    TbmmKernel qbmm;
    qbmm(params);
}
