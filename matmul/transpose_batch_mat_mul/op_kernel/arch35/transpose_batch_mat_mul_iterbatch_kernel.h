/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file transpose_batch_mat_mul_iterbatch_kernel.h
 * \brief TBMM TensorAPI(Blaze) iterbatch wrapper, 对应batch_mat_mul_v3_iterbatch.h:
 *        等batch场景L1装载iterBatchL1个batch + L0按iterBatchL0分批mmad,
 *        支持x1 mbk非连续(PERM_X1=[1,0,2]) / x2 nbk非连续视图(transBatchB) / bmn输出(permY=[0,1,2])
 */

#ifndef TRANSPOSE_BATCH_MAT_MUL_ITERBATCH_KERNEL_H
#define TRANSPOSE_BATCH_MAT_MUL_ITERBATCH_KERNEL_H

#include "blaze/gemm/kernel/kernel_universal.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/block/block_scheduler_matmul_iterbatch.h"
#include "blaze/epilogue/block/block_epilogue_empty.h"
#include "blaze/gemm/policy/dispatch_policy.h"

namespace TransposeBatchMatMulAdvanced {

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class A_LAYOUT, class B_LAYOUT, class C_LAYOUT,
          uint64_t PERM_X1 = 0>
__aicore__ inline void TBMMIterBatchTensorKernel(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR cGM,
                                                 GM_ADDR workspaceGM, const BatchMatMulV3TilingData& tilingData)
{
    // 定义矩阵的类型和布局
    using AType = A_TYPE;
    using BType = B_TYPE;
    using BiasType = BIAS_TYPE;
    using OutType = C_TYPE;

    using LayoutA = A_LAYOUT;
    using LayoutB = B_LAYOUT;
    using LayoutC = C_LAYOUT;
    using LayoutBias = LayoutC;

    // 定义shape的形状，tuple保存 m n k batch
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;

    // 定义scheduler类型
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerMatmulIterBatch<ProblemShape>;

    // 定义MMAD类型: NonContiguousType标记x1为mbk非连续存储(permX1=[1,0,2])
    using DispatchPolicy = Blaze::Gemm::MatmulIterBatch<
        Blaze::Gemm::MatMulL0C2Out::ON_THE_FLY, 0,
        (PERM_X1 == 1 ? static_cast<uint64_t>(Blaze::Gemm::NoContiguousType::NON_CONTIGUOUS_TYPE_PERM_X1) : 0)>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, LayoutA, BType, LayoutB, OutType, LayoutC,
                                                    BiasType, LayoutBias>;

    // ON_THE_FLY场景AIC直出GM, 无AIV epilogue
    using BlockEpilogue = Blaze::Gemm::Block::BlockEpilogueEmpty;

    // 定义Kernel类型
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;
    using SchedulerParams = typename BlockScheduler::Params;

    SchedulerParams schParams = {static_cast<uint32_t>(tilingData.matMulTilingData.tCubeTiling.baseM),
                                 static_cast<uint32_t>(tilingData.matMulTilingData.tCubeTiling.baseN),
                                 static_cast<uint32_t>(tilingData.matMulTilingData.tCubeTiling.baseK),
                                 tilingData.iterBatchL1,
                                 tilingData.iterBatchL0,
                                 static_cast<uint8_t>(tilingData.matMulTilingData.mmadParam),
                                 static_cast<uint32_t>(tilingData.matMulTilingData.l2CacheDisable),
                                 tilingData.transBatchB};

    Params params = {{tilingData.matMulTilingData.tCubeTiling.M, tilingData.matMulTilingData.tCubeTiling.N,
                      tilingData.matMulTilingData.tCubeTiling.Ka, tilingData.cBatchDimAll}, // shape
                     {aGM, bGM, cGM, biasGM, static_cast<uint64_t>(tilingData.matMulTilingData.tCubeTiling.M),
                      static_cast<uint64_t>(tilingData.matMulTilingData.tCubeTiling.N),
                      static_cast<uint64_t>(tilingData.matMulTilingData.tCubeTiling.Ka),
                      static_cast<uint64_t>(tilingData.matMulTilingData.tCubeTiling.baseM),
                      static_cast<uint64_t>(tilingData.matMulTilingData.tCubeTiling.baseN),
                      static_cast<uint64_t>(tilingData.matMulTilingData.tCubeTiling.baseK),
                      static_cast<uint64_t>(tilingData.iterBatchL1), static_cast<uint64_t>(tilingData.iterBatchL0),
                      tilingData.transBatchB}, // mmad params
                     {},                       // epilogue params
                     schParams};

    MatmulKernel mm;
    mm(params);
}
} // namespace TransposeBatchMatMulAdvanced
#endif // TRANSPOSE_BATCH_MAT_MUL_ITERBATCH_KERNEL_H
