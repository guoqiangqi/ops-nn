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
 * \file qbmmia_mx_basic_api_cmct.h
 * \brief DAV_9201 MX kernel for QuantBatchMatmulInplaceAdd.
 */
#pragma once

#include "quant_batch_matmul_inplace_add_tiling_data.h"
#include "cmct/block/block_mmad_mx.h"
#include "cmct/block/block_scheduler_policy.h"
#include "cmct/block/block_scheduler_utils.h"
#include "cmct/epilogue/block_epilogue_empty.h"
#include "cmct/kernel/kernel_qbmm_mx.h"

using namespace Cmct;
using namespace Cmct::Gemm;

template <class A_TYPE, class B_TYPE, class C_TYPE, class aLayout, class bLayout, class cLayout,
          uint64_t FULL_LOAD_MODE = 0>
__aicore__ inline void QbmmiaMxBasicApiKernel(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR scale, GM_ADDR perTokenScale,
                                              GM_ADDR cGM, const void* tilingData)
{
    using L1TileShape = AscendC::Shape<_0, _0, _0>;
    using L0TileShape = AscendC::Shape<_0, _0, _0>;
    using AType = A_TYPE;
    using BType = B_TYPE;
    using BiasType = float;
    using OutType = C_TYPE;
    using BlockEpilogue = Block::BlockEpilogueEmpty;
    using ProblemShape = MatmulShape;
    using BlockScheduler = Cmct::Gemm::QuantBatchMatmulV3Scheduler<FULL_LOAD_MODE>;
    using DispatchPolicy = MatmulWithScale<AscendC::Shape<_0, _0, _0, _0>, FULL_LOAD_MODE>;
    using BlockMmad = Block::BlockMmadMx<DispatchPolicy, L1TileShape, L0TileShape, AType, aLayout, BType, bLayout,
                                         OutType, cLayout, BiasType, cLayout, void>;
    using MatmulKernel =
        Cmct::Gemm::Kernel::QuantMmBatchMX<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler, true>;
    using Params = typename MatmulKernel::Params;
    using QBMMTiling = typename MatmulKernel::QBMMTiling;

    const auto& tiling = *static_cast<const QMMIA::QbmmiaTilingData*>(tilingData);
    const auto& matmulTiling = tiling.matmulTiling;
    const auto& slidingWindowParams = tiling.adaptiveSlidingWin;
    const QBMMTiling qbmmParams{tiling.params.batchA1,
                                tiling.params.batchA2,
                                tiling.params.batchA3,
                                tiling.params.batchA4,
                                tiling.params.batchB1,
                                tiling.params.batchB2,
                                tiling.params.batchB3,
                                tiling.params.batchB4,
                                tiling.params.batchC1,
                                tiling.params.batchC2,
                                tiling.params.batchC3,
                                tiling.params.batchC4,
                                tiling.params.biasThreeDim,
                                matmulTiling.baseM,
                                matmulTiling.baseN,
                                matmulTiling.baseK,
                                static_cast<uint32_t>(matmulTiling.isBias),
                                static_cast<uint32_t>(matmulTiling.dbL0C)};
    const Params params = {
        {matmulTiling.m, matmulTiling.n, matmulTiling.k, tiling.params.batchC},
        {aGM, bGM, cGM, nullptr, perTokenScale, scale},
        {matmulTiling.kBL1, matmulTiling.scaleKL1, matmulTiling.nBufferNum},
        {matmulTiling.baseM,
         matmulTiling.baseN,
         slidingWindowParams.mTailTile,
         slidingWindowParams.nTailTile,
         slidingWindowParams.mBaseTailSplitCnt,
         slidingWindowParams.nBaseTailSplitCnt,
         slidingWindowParams.mTailMain,
         slidingWindowParams.nTailMain,
         slidingWindowParams.windowLen},
        qbmmParams};

    MatmulKernel qbmm;
    qbmm(params);
}
