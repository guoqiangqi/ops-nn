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
 * \file qbmm_mx_tensor_api_blaze.h
 * \brief Quantized batch matrix multiplication with MX basic-api and StreamK Blaze kernels.
 */
#pragma once

#include "blaze/epilogue/block/block_epilogue_empty.h"
#include "blaze/epilogue/block/block_epilogue_qbmm_streamk.h"
#include "blaze/gemm/block/block_mmad_mx_streamk.h"
#include "blaze/gemm/block/block_mmad_qbmm_mx.h"
#include "blaze/gemm/block/block_scheduler_qbmm.h"
#include "blaze/gemm/block/block_scheduler_qbmm_streamk.h"
#include "blaze/gemm/kernel/kernel_qbmm_mx.h"
#include "blaze/gemm/kernel/kernel_qbmm_streamk.h"

using namespace Blaze::Gemm;

template <
    class A_TYPE, class B_TYPE, class C_TYPE, class aLayout, class bLayout, class cLayout, uint64_t FULL_LOAD_MODE = 0>
__aicore__ inline void QbmmMxBasicBlazeApiKernel(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR scale, GM_ADDR bias, GM_ADDR perTokenScale, GM_ADDR cGM, const void* tilingData)
{
    if ASCEND_IS_AIV {
        return;
    }

    using AType = A_TYPE;
    using BType = B_TYPE;
    using BiasType = float;
    using OutType = C_TYPE;
    using BlockEpilogue = Block::BlockEpilogueEmpty;
    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockScheduler =
        Block::BlockSchedulerQuantBatchMatmulV3<ProblemShape, FULL_LOAD_MODE, aLayout, bLayout, AType>;
    using DispatchPolicy = MatmulWithScaleMx<FULL_LOAD_MODE, false>;
    using BlockMmad =
        Block::BlockMmad<DispatchPolicy, AType, aLayout, BType, bLayout, OutType, cLayout, BiasType, cLayout>;
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;

    const DequantBmm::QuantBatchMatmulV3BasicAPITilingData* quantBmmTilingData =
        static_cast<const DequantBmm::QuantBatchMatmulV3BasicAPITilingData*>(tilingData);
    DequantBmm::BasicAPICubeTiling matmulTiling = quantBmmTilingData->matmulTiling;
    DequantBmm::SlidingWindowParams slidingWindowParams = quantBmmTilingData->adaptiveSlidingWin;

    using QBMMTiling = typename MatmulKernel::QBMMTiling;
    QBMMTiling qbmmParams{
        quantBmmTilingData->params.batchA1,
        quantBmmTilingData->params.batchA2,
        quantBmmTilingData->params.batchA3,
        quantBmmTilingData->params.batchA4,
        quantBmmTilingData->params.batchB1,
        quantBmmTilingData->params.batchB2,
        quantBmmTilingData->params.batchB3,
        quantBmmTilingData->params.batchB4,
        quantBmmTilingData->params.batchC1,
        quantBmmTilingData->params.batchC2,
        quantBmmTilingData->params.batchC3,
        quantBmmTilingData->params.batchC4,
        quantBmmTilingData->params.biasThreeDim,
        matmulTiling.baseM,
        matmulTiling.baseN,
        matmulTiling.baseK,
        static_cast<uint32_t>(matmulTiling.isBias),
        static_cast<uint32_t>(matmulTiling.dbL0C)};

    Params params = {
        {matmulTiling.m, matmulTiling.n, matmulTiling.k, quantBmmTilingData->params.batchC},
        {aGM, bGM, cGM, bias, perTokenScale, scale},
        {matmulTiling.stepKb * matmulTiling.baseK, matmulTiling.scaleKL1, matmulTiling.nBufferNum},
        {matmulTiling.baseM, matmulTiling.baseN, slidingWindowParams.mTailTile, slidingWindowParams.nTailTile,
         slidingWindowParams.mBaseTailSplitCnt, slidingWindowParams.nBaseTailSplitCnt, slidingWindowParams.mTailMain,
         slidingWindowParams.nTailMain},
        qbmmParams};

    MatmulKernel qbmm;
    qbmm(params);
}

template <
    class A_TYPE, class B_TYPE, class C_TYPE, class aLayout, class bLayout, class cLayout, uint64_t FULL_LOAD_MODE = 0>
__aicore__ inline void QbmmMxStreamKApiKernel(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR scale, GM_ADDR bias, GM_ADDR perTokenScale, GM_ADDR cGM,
    GM_ADDR workspaceGm, const void* tilingData)
{
    using AType = A_TYPE;
    using BType = B_TYPE;
    using BiasType = float;
    using OutType = C_TYPE;
    using WorkspaceType = float;
    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>;
    using DispatchPolicy = MatmulMultiBlockWithStreamK<>;
    using BlockEpilogue = Block::BlockEpilogueQBmmStreamK<WorkspaceType, OutType, DispatchPolicy>;
    using BlockScheduler = Block::BlockSchedulerQBmmStreamK<ProblemShape>;
    using BlockMmad =
        Block::BlockMmad<DispatchPolicy, AType, aLayout, BType, bLayout, OutType, cLayout, BiasType, cLayout>;
    using MatmulKernel = Kernel::KernelQBmmStreamK<ProblemShape, BlockMmad, BlockScheduler, BlockEpilogue>;
    using Params = typename MatmulKernel::Params;

    const DequantBmm::QuantBatchMatmulV3BasicAPITilingData* quantBmmTilingData =
        static_cast<const DequantBmm::QuantBatchMatmulV3BasicAPITilingData*>(tilingData);
    DequantBmm::BasicAPICubeTiling matmulTiling = quantBmmTilingData->matmulTiling;

    typename MatmulKernel::QBMMStreamKParams qbmmParams{
        quantBmmTilingData->params.batchA1,
        quantBmmTilingData->params.batchA2,
        quantBmmTilingData->params.batchA3,
        quantBmmTilingData->params.batchA4,
        quantBmmTilingData->params.batchB1,
        quantBmmTilingData->params.batchB2,
        quantBmmTilingData->params.batchB3,
        quantBmmTilingData->params.batchB4,
        quantBmmTilingData->params.batchC1,
        quantBmmTilingData->params.batchC2,
        quantBmmTilingData->params.batchC3,
        quantBmmTilingData->params.batchC4,
        quantBmmTilingData->params.biasThreeDim,
        matmulTiling.baseM,
        matmulTiling.baseN,
        matmulTiling.baseK,
        static_cast<uint32_t>(matmulTiling.isBias),
        static_cast<uint32_t>(matmulTiling.dbL0C)};

    Params params{
        {matmulTiling.m, matmulTiling.n, matmulTiling.k, quantBmmTilingData->params.batchC},
        {aGM, bGM, cGM, bias, perTokenScale, scale, workspaceGm},
        {{matmulTiling.usedCoreNum, matmulTiling.baseM, matmulTiling.baseN, matmulTiling.baseK,
          matmulTiling.singleCoreK, matmulTiling.kL1, 0},
         quantBmmTilingData->params.batchA1,
         quantBmmTilingData->params.batchA2,
         quantBmmTilingData->params.batchA3,
         quantBmmTilingData->params.batchA4,
         quantBmmTilingData->params.batchB1,
         quantBmmTilingData->params.batchB2,
         quantBmmTilingData->params.batchB3,
         quantBmmTilingData->params.batchB4,
         quantBmmTilingData->params.batchC1,
         quantBmmTilingData->params.batchC2,
         quantBmmTilingData->params.batchC3,
         quantBmmTilingData->params.batchC4},
        {cGM, workspaceGm},
        qbmmParams};

    MatmulKernel qbmm;
    qbmm(params);
}

template <
    class A_TYPE, class B_TYPE, class C_TYPE, class aLayout, class bLayout, class cLayout, uint64_t FULL_LOAD_MODE = 0>
__aicore__ inline void QbmmMxBasicApiKernel(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR scale, GM_ADDR bias, GM_ADDR perTokenScale, GM_ADDR cGM,
    GM_ADDR workspaceGm, const void* tilingData)
{
    const DequantBmm::QuantBatchMatmulV3BasicAPITilingData* quantBmmTilingData =
        static_cast<const DequantBmm::QuantBatchMatmulV3BasicAPITilingData*>(tilingData);
    DequantBmm::BasicAPICubeTiling matmulTiling = quantBmmTilingData->matmulTiling;

    if (matmulTiling.usedCoreNum != 0U && matmulTiling.singleCoreK != 0U && matmulTiling.kL1 != 0U) {
        QbmmMxStreamKApiKernel<A_TYPE, B_TYPE, C_TYPE, aLayout, bLayout, cLayout, FULL_LOAD_MODE>(
            aGM, bGM, scale, bias, perTokenScale, cGM, workspaceGm, tilingData);
        return;
    }

    QbmmMxBasicBlazeApiKernel<A_TYPE, B_TYPE, C_TYPE, aLayout, bLayout, cLayout, FULL_LOAD_MODE>(
        aGM, bGM, scale, bias, perTokenScale, cGM, tilingData);
}
