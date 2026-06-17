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
 * \file qbmm_mx_tensor_api_blaze.h
 * \brief Quantized batch matrix multiplication using StreamK pipeline
 */
#pragma once

#include "blaze/gemm/kernel/kernel_qbmm_streamk.h"
#include "blaze/epilogue/block/block_epilogue_matmul_streamk.h"
#include "blaze/gemm/block/block_scheduler_qbmm_streamk.h"
#include "blaze/gemm/block/block_mmad_qbmm_mx.h"

using namespace Blaze::Gemm;

template <
    class A_TYPE, class B_TYPE, class C_TYPE, class aLayout, class bLayout, class cLayout, uint64_t FULL_LOAD_MODE = 0>
__aicore__ inline void QbmmMxBasicApiKernel(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR scale, GM_ADDR bias, GM_ADDR perTokenScale, GM_ADDR cGM,
    GM_ADDR workspaceGm, const void* tilingData)
{
    using AType = A_TYPE;
    using BType = B_TYPE;
    using BiasType = float;
    using OutType = C_TYPE;
    using WorkspaceType = float;

    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>;

    using DispatchPolicy = MatmulWithScaleMx<FULL_LOAD_MODE, false, KernelQbmmMultiBlockStreamK>;

    using BlockEpilogue = Block::BlockEpilogueMatmulStreamK<WorkspaceType, OutType, DispatchPolicy>;

    using BlockScheduler = Block::BlockSchedulerQBmmStreamK<ProblemShape>;

    using BlockMmad = Block::BlockMmad<DispatchPolicy, AType, aLayout, BType, bLayout, OutType, cLayout, BiasType, cLayout>;

    using MatmulKernel = Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;

    const DequantBmm::QuantBatchMatmulV3BasicAPITilingData* quantBmmTilingData_;
    quantBmmTilingData_ = static_cast<const DequantBmm::QuantBatchMatmulV3BasicAPITilingData*>(tilingData);
    DequantBmm::BasicAPICubeTiling matmulTiling = quantBmmTilingData_->matmulTiling;
    DequantBmm::SlidingWindowParams slidingWindowParams = quantBmmTilingData_->adaptiveSlidingWin;

    typename MatmulKernel::QBMMStreamKParams qbmmParams{
        quantBmmTilingData_->params.batchA1,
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
        matmulTiling.baseM,
        matmulTiling.baseN,
        matmulTiling.scaleKL1,
        static_cast<uint32_t>(matmulTiling.isBias),
        static_cast<uint32_t>(matmulTiling.dbL0C)};

    Params params{
        {matmulTiling.m, matmulTiling.n, matmulTiling.k, quantBmmTilingData_->params.batchC},
        {aGM, bGM, cGM, bias, perTokenScale, scale, workspaceGm},
        {cGM, workspaceGm},
        {matmulTiling.usedCoreNum, matmulTiling.baseM, matmulTiling.baseN, matmulTiling.baseK,
         matmulTiling.singleCoreK, matmulTiling.kL1},
        qbmmParams};

    MatmulKernel qbmm;
    qbmm(params);
}
