/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file transpose_quant_batch_mat_mul_mx.h
 * \brief
 */
#pragma once
#include "blaze/gemm/block/block_scheduler_qbmm.h"
#include "blaze/epilogue/block/block_epilogue_empty.h"
#include "blaze/gemm/block/block_mmad_qbmm_mx.h"
#include "blaze/gemm/kernel/kernel_tqbmm_mx.h"

template <class A_TYPE, class B_TYPE, class SCALE_TYPE, class C_TYPE, class BIAS_TYPE, class aLayout, class bLayout,
          class cLayout, uint64_t FULL_LOAD_MODE = 0, uint64_t PERM_X1 = 0, uint64_t NON_CONTIGUOUS_TYPE = 0>
__aicore__ inline void TqbmmMxTensorApiKernel(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR scale, GM_ADDR bias,
                                              GM_ADDR perTokenScale, GM_ADDR cGM, const void* tilingData)
{
    using AType = A_TYPE;
    using BType = B_TYPE;
    using BiasType = BIAS_TYPE;
    using X2ScaleType = SCALE_TYPE;
    using OutType = C_TYPE;
    using L0CType = typename AscendC::GetMmDstType<AType>::Type;

    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueEmpty;

    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>;

    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerQuantBatchMatmulV3<ProblemShape, FULL_LOAD_MODE, aLayout,
                                                                                bLayout, AType>;

    using DispatchPolicy = Blaze::Gemm::MatmulWithScaleMx<FULL_LOAD_MODE, false, Blaze::Gemm::KernelMmadMultiBlockTQBMM,
                                                       Blaze::Gemm::L0C2UB_MODE_NONE, (PERM_X1 == 1 ? static_cast<uint64_t>(Blaze::Gemm::NoContiguousType::NON_CONTIGUOUS_TYPE_PERM_X1) : 0)>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, aLayout, BType, bLayout, OutType, cLayout,
                                                    BiasType, cLayout>;

    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;
    const DequantBmm::QuantBatchMatmulV3BasicAPITilingData&
        quantBmmTilingData = *static_cast<const DequantBmm::QuantBatchMatmulV3BasicAPITilingData*>(tilingData);
    const DequantBmm::QuantBatchMatmulV3BasicAPIDataParams& dataParams = quantBmmTilingData.params;
    const DequantBmm::BasicAPICubeTiling& matmulTiling = quantBmmTilingData.matmulTiling;
    const DequantBmm::SlidingWindowParams& slidingWindowParams = quantBmmTilingData.adaptiveSlidingWin;
    MatmulKernel{}(
        Params{{matmulTiling.m, matmulTiling.n, matmulTiling.k, dataParams.batchC},
               {aGM, bGM, cGM, bias, perTokenScale, scale}, // gm addr
               {matmulTiling.kBL1, matmulTiling.scaleKL1, matmulTiling.nBufferNum},
               {matmulTiling.baseM, matmulTiling.baseN, slidingWindowParams.mTailTile, slidingWindowParams.nTailTile,
                slidingWindowParams.mBaseTailSplitCnt, slidingWindowParams.nBaseTailSplitCnt,
                slidingWindowParams.mTailMain, slidingWindowParams.nTailMain},
               {dataParams.batchA1, dataParams.batchA2, dataParams.batchA3, dataParams.batchA4, dataParams.batchB1,
                dataParams.batchB2, dataParams.batchB3, dataParams.batchB4, dataParams.batchC1, dataParams.batchC2,
                dataParams.batchC3, dataParams.batchC4, dataParams.biasThreeDim, matmulTiling.baseM, matmulTiling.baseN,
                matmulTiling.baseK, matmulTiling.isBias, matmulTiling.dbL0C, matmulTiling.weightMustHitL2}});
}
