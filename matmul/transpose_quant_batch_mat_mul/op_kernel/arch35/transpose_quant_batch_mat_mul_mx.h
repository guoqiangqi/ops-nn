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
          class cLayout, uint64_t FULL_LOAD_MODE = 0, uint64_t NON_CONTIGUOUS_TYPE = 0>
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
                          quantBmmTilingData_->params.x1QuantMode,
                          quantBmmTilingData_->params.x2QuantMode,
                          matmulTiling.kAL1,
                          matmulTiling.kBL1,
                          matmulTiling.nBufferNum,
                          static_cast<uint32_t>(matmulTiling.baseM),
                          static_cast<uint32_t>(matmulTiling.baseN),
                          static_cast<uint32_t>(matmulTiling.baseK),
                          static_cast<uint32_t>(matmulTiling.isBias),
                          static_cast<uint32_t>(matmulTiling.dbL0C),
                          static_cast<uint32_t>(matmulTiling.weightMustHitL2)};

    EpilogueParams epilogueParams{scale,
                                  perTokenScale,
                                  bias,
                                  cGM,
                                  static_cast<int64_t>(matmulTiling.m),
                                  static_cast<int64_t>(matmulTiling.n),
                                  static_cast<int64_t>(matmulTiling.baseM),
                                  static_cast<int64_t>(matmulTiling.baseN),
                                  quantBmmTilingData_->params.x1QuantMode,
                                  quantBmmTilingData_->params.x2QuantMode,
                                  static_cast<bool>(matmulTiling.isBias),
                                  quantBmmTilingData_->params.biasDtype};

    const ProblemShape problemShape{static_cast<int64_t>(matmulTiling.m), static_cast<int64_t>(matmulTiling.n),
                                    static_cast<int64_t>(matmulTiling.k),
                                    static_cast<int64_t>(quantBmmTilingData_->params.batchC)};
    const typename BlockMmad::BlockShape l0TileShape{static_cast<int64_t>(matmulTiling.baseM),
                                                     static_cast<int64_t>(matmulTiling.baseN),
                                                     static_cast<int64_t>(matmulTiling.baseK), 0};
    Params params = {
        problemShape,
        {aGM, bGM, problemShape, l0TileShape, static_cast<uint64_t>(qbmmParams.kAL1),
         static_cast<uint64_t>(qbmmParams.kBL1), static_cast<uint64_t>(qbmmParams.nBufferNum), qbmmParams.dbL0C > 1},
        {matmulTiling.baseM, matmulTiling.baseN, slidingWindowParams.mTailTile, slidingWindowParams.nTailTile,
         slidingWindowParams.mBaseTailSplitCnt, slidingWindowParams.nBaseTailSplitCnt, slidingWindowParams.mTailMain,
         slidingWindowParams.nTailMain},
        qbmmParams,
        epilogueParams};
    MatmulKernel tqbmm;
    tqbmm(params);
}
