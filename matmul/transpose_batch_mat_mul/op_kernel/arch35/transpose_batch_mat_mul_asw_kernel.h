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
 * \file transpose_batch_mat_mul_asw_kernel.h
 * \brief
 */
#ifndef TRANSPOSE_BATCH_MAT_MUL_ASW_KERNEL_H
#define TRANSPOSE_BATCH_MAT_MUL_ASW_KERNEL_H

#include "blaze/gemm/kernel/kernel_universal.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/block/block_scheduler_matmul_basic.h"
#include "blaze/epilogue/block/block_epilogue_empty.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/gemm/utils/layout_utils.h"
#include "blaze/gemm/utils/common_utils.h"
#include "transpose_batch_mat_mul_tiling_key_public.h"

namespace TransposeBatchMatMulAdvanced {

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class A_LAYOUT, class B_LAYOUT, class C_LAYOUT,
          uint64_t PERM_X1 = 0, uint64_t PERM_Y = TRANSPOSE_BATCH_MAT_MUL_PERM_Y_1_0_2,
          uint64_t NON_CONTIGUOUS_TYPE = TRANSPOSE_BATCH_MAT_MUL_CONTIGUOUS, uint64_t FULL_LOAD_MODE = 0,
          uint64_t FUSED_OP_TYPE = 0>
__aicore__ inline void TBMMTensorKernel(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR scalesGM, GM_ADDR cGM,
                                        GM_ADDR workspaceGM, const BatchMatMulV3TilingData& tilingData,
                                        int64_t batch = 0)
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
    using NonContiguousType = Blaze::Gemm::NoContiguousType;

    // m, n, k, batch, splitBatch; output layout is selected independently.
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t, int64_t>;

    static constexpr bool isFp32 = (AscendC::Std::is_same_v<BType, float>);
    static constexpr bool isNDFormat = !(Blaze::Gemm::IsWeightNz<LayoutB>::value);
    // 定义scheduler类型
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerMatmulBasic<ProblemShape, FULL_LOAD_MODE, isFp32,
                                                                         isNDFormat>;
    // 复用tiling的输入分类；A-only MBK沿用PERM_X1。
    constexpr auto inputNonContiguousType = NON_CONTIGUOUS_TYPE == TRANSPOSE_BATCH_MAT_MUL_CONTIGUOUS &&
                                                    PERM_X1 == TRANSPOSE_BATCH_MAT_MUL_PERM_X1_1_0_2 ?
                                                NonContiguousType::NON_CONTIGUOUS_TYPE_PERM_X1 :
                                                static_cast<NonContiguousType>(NON_CONTIGUOUS_TYPE);
    // MBN输出显式选择C/AC/BC/ABC，不再组合位标志。
    constexpr auto nonContiguousType = PERM_Y == TRANSPOSE_BATCH_MAT_MUL_PERM_Y_0_1_2 ?
                                           inputNonContiguousType :
                                       inputNonContiguousType == NonContiguousType::NON_CONTIGUOUS_TYPE_PERM_X1 ?
                                           NonContiguousType::NON_CONTIGUOUS_TYPE_AC_TRANSPOSE :
                                       inputNonContiguousType == NonContiguousType::NON_CONTIGUOUS_TYPE_AB_TRANSPOSE ?
                                           NonContiguousType::NON_CONTIGUOUS_TYPE_ABC_TRANSPOSE :
                                       inputNonContiguousType == NonContiguousType::NON_CONTIGUOUS_TYPE_B_TRANSPOSE ?
                                           NonContiguousType::NON_CONTIGUOUS_TYPE_BC_TRANSPOSE :
                                           NonContiguousType::NON_CONTIGUOUS_TYPE_C_TRANSPOSE;
    using DispatchPolicy = Blaze::Gemm::MatmulMultiBlockBasic<FULL_LOAD_MODE, FUSED_OP_TYPE,
                                                              Blaze::Gemm::KernelMmadMultiBlockBasic,
                                                              static_cast<uint64_t>(nonContiguousType)>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, LayoutA, BType, LayoutB, OutType, LayoutC,
                                                    BiasType, LayoutBias>;

    // 定义BlockEpilogue类型
    using BlockEpilogue = Blaze::Gemm::Block::BlockEpilogueEmpty;

    // 定义Kernel类型
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;
    const auto& cubeTiling = tilingData.matMulTilingData.tCubeTiling;
    Params params = {
        {cubeTiling.M, cubeTiling.N, cubeTiling.Ka, tilingData.cBatchDimAll, tilingData.batchSplitFactor},
        {aGM, bGM, cGM, biasGM, nullptr, nullptr, tilingData.mL1, tilingData.nL1, tilingData.kL1,
         static_cast<uint32_t>(tilingData.matMulTilingData.tCubeTiling.baseM),
         static_cast<uint32_t>(tilingData.matMulTilingData.tCubeTiling.baseN),
         static_cast<uint32_t>(tilingData.matMulTilingData.tCubeTiling.baseK), tilingData.l1BufferNum,
         static_cast<uint8_t>(tilingData.matMulTilingData.tCubeTiling.dbL0C), scalesGM}, // blockMmad args
        {},                                                                              // blockEpilogue args
        {tilingData.mL1, tilingData.nL1, tilingData.kL1,                                 // blockScheduler args
         static_cast<uint32_t>(tilingData.matMulTilingData.tCubeTiling.baseM),
         static_cast<uint32_t>(tilingData.matMulTilingData.tCubeTiling.baseN),
         static_cast<uint32_t>(tilingData.matMulTilingData.tCubeTiling.baseK), tilingData.matMulTilingData.mTailCnt,
         tilingData.matMulTilingData.nTailCnt, tilingData.matMulTilingData.mBaseTailSplitCnt,
         tilingData.matMulTilingData.nBaseTailSplitCnt, tilingData.matMulTilingData.mTailMain,
         tilingData.matMulTilingData.nTailMain, static_cast<uint8_t>(tilingData.matMulTilingData.mmadParam),
         static_cast<uint32_t>(tilingData.matMulTilingData.l2CacheDisable), tilingData.sliceM, tilingData.srcNdStride,
         tilingData.innerBatch}};
    MatmulKernel mm;
    mm(params);
}
} // namespace TransposeBatchMatMulAdvanced
#endif
