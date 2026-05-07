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
 * \file qbmm_mx_basic_api_cmct.h
 * \brief
 */
#pragma once
#include "cmct/block/block_scheduler_policy.h"
#include "cmct/block/block_scheduler_utils.h"
#include "cmct/epilogue/block_epilogue_empty.h"
#include "cmct/block/block_mmad_mx.h"
#include "cmct/kernel/kernel_qbmm_mx.h"
using namespace Cmct;
using namespace Cmct::Gemm;
template <
    class A_TYPE, class B_TYPE, class C_TYPE, class aLayout, class bLayout, class cLayout, uint64_t FULL_LOAD_MODE = 0>
__aicore__ inline void QbmmMxBasicApiKernel(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR scale, GM_ADDR bias, GM_ADDR perTokenScale, GM_ADDR cGM, const void* tilingData)
{
    // 定义L1和L0的TileShape
    using L1TileShape = AscendC::Shape<_0, _0, _0>;
    using L0TileShape = AscendC::Shape<_0, _0, _0>;

    // 定义矩阵的类型和布局
    using AType = A_TYPE;
    using BType = B_TYPE;
    using BiasType = float;
    using OutType = C_TYPE;

    // 定义BlockEpilogue类型
    using BlockEpilogue = Block::BlockEpilogueEmpty;

    // 定义shape的形状，tuple保存 m n k batch
    using ProblemShape = MatmulShape;

    // 定义scheduler类型 来自block_scheduler_policy.h
    using BlockScheduler = Cmct::Gemm::QuantBatchMatmulV3Scheduler<FULL_LOAD_MODE>;

    // 定义MMAD类型
    using DispatchPolicy = MatmulWithScale<AscendC::Shape<_0, _0, _0, _0>, FULL_LOAD_MODE>;
    using BlockMmad = Block::BlockMmadMx<
        DispatchPolicy, L1TileShape, L0TileShape, AType, aLayout, BType, bLayout, OutType, cLayout, BiasType, cLayout,
        void>;

    // 定义Kernel类型
    using MatmulKernel =
        Cmct::Gemm::Kernel::QuantMmBatchMX<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler, false>;
    using Params = typename MatmulKernel::Params;
    const DequantBmm::QuantBatchMatmulV3BasicAPITilingData* quantBmmTilingData_ =
        static_cast<const DequantBmm::QuantBatchMatmulV3BasicAPITilingData*>(tilingData);
    
    using QBMMTiling = typename MatmulKernel::QBMMTiling;
    QBMMTiling qbmmParams{quantBmmTilingData_->params.batchA1,
                          quantBmmTilingData_->params.batchA2,
                          quantBmmTilingData_->params.batchA3,
                          quantBmmTilingData_->params.batchA4,
                          quantBmmTilingData_->params.batchB1,
                          quantBmmTilingData_->params.batchB2,
                          quantBmmTilingData_->params.batchB3,
                          quantBmmTilingData_->params.batchB4,
                          quantBmmTilingData_->params.batchC1,
                          quantBmmTilingData_->params.batchC2,
                          quantBmmTilingData_->params.batchC3,
                          quantBmmTilingData_->params.batchC4,
                          quantBmmTilingData_->params.biasThreeDim,
quantBmmTilingData_->matmulTiling.baseM, quantBmmTilingData_->matmulTiling.baseN, quantBmmTilingData_->matmulTiling.baseK,
                           static_cast<uint32_t>(quantBmmTilingData_->matmulTiling.isBias),
                           static_cast<uint32_t>(quantBmmTilingData_->matmulTiling.dbL0C)};
    Params params = {
        {quantBmmTilingData_->matmulTiling.m, quantBmmTilingData_->matmulTiling.n, quantBmmTilingData_->matmulTiling.k, quantBmmTilingData_->params.batchC},
        {aGM, bGM, cGM, bias, perTokenScale, scale}, // gm addr
        {quantBmmTilingData_->matmulTiling.stepKb * quantBmmTilingData_->matmulTiling.baseK, quantBmmTilingData_->matmulTiling.scaleKL1, quantBmmTilingData_->matmulTiling.nBufferNum},
        {quantBmmTilingData_->matmulTiling.baseM, quantBmmTilingData_->matmulTiling.baseN, quantBmmTilingData_->adaptiveSlidingWin.mTailTile, quantBmmTilingData_->adaptiveSlidingWin.nTailTile,
         quantBmmTilingData_->adaptiveSlidingWin.mBaseTailSplitCnt, quantBmmTilingData_->adaptiveSlidingWin.nBaseTailSplitCnt, quantBmmTilingData_->adaptiveSlidingWin.mTailMain,
         quantBmmTilingData_->adaptiveSlidingWin.nTailMain},
        qbmmParams};
    MatmulKernel qbmm;
    qbmm(params);
}

