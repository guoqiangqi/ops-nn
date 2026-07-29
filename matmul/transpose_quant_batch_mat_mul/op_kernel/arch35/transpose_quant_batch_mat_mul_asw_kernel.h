/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TRANSPOSE_QUANT_BATCH_MAT_MUL_ASW_KERNEL_H
#define TRANSPOSE_QUANT_BATCH_MAT_MUL_ASW_KERNEL_H

#include "blaze/gemm/kernel/kernel_tqbmm_mx.h"
#include "blaze/gemm/kernel/kernel_tqbmm_cube.h"
#include "blaze/gemm/kernel/kernel_tqbmm_mix.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/block/block_mmad_qbmm_mx.h"
#include "blaze/gemm/block/block_mmad_a8w8_fixpipe_quant.h"
#include "blaze/gemm/block/block_mmad_a8w8_mix.h"
#include "blaze/gemm/block/block_scheduler_matmul_basic.h"
#include "blaze/epilogue/block/block_epilogue_dequant.h"
#include "blaze/epilogue/block/block_epilogue_empty.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/gemm/utils/layout_utils.h"
#include "blaze/gemm/utils/common_utils.h"

namespace TransposeQuantBatchMatMulAdvanced {

template <class A_TYPE, class B_TYPE, class SCALE_TYPE, class BIAS_TYPE, class PT_SCALE_TYPE, class C_TYPE,
          class A_LAYOUT, class B_LAYOUT, class C_LAYOUT, uint64_t PERM_X1 = 0>
__aicore__ inline void TQBMMTensorKernelMX(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR x1ScaleGM, GM_ADDR x2ScaleGM,
                                           GM_ADDR cGM, const BatchMatMulV3TilingData& tilingData)
{
    using AType = A_TYPE;
    using BType = B_TYPE;
    using ScaleType = SCALE_TYPE;
    using BiasType = BIAS_TYPE;
    using OutType = C_TYPE;

    using LayoutA = A_LAYOUT;
    using LayoutB = B_LAYOUT;
    using LayoutC = C_LAYOUT;
    using LayoutBias = LayoutC;

    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t, int64_t>;

    static constexpr bool isNDFormat = !(Blaze::Gemm::IsWeightNz<LayoutB>::value);
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerMatmulBasic<ProblemShape, 0, false, isNDFormat>;

    using DispatchPolicy =
        Blaze::Gemm::MatmulWithScaleMx<0, false, Blaze::Gemm::KernelMmadMultiBlockTQBMM_MX>;
    using BlockMmad =
        Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, LayoutA, BType, LayoutB, OutType, LayoutC, BiasType,
                                      LayoutBias>;
    using BlockEpilogue = Blaze::Gemm::Block::BlockEpilogueEmpty;

    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;

    uint64_t scaleKLen = Blaze::Gemm::CeilDiv(
        static_cast<int64_t>(tilingData.matMulTilingData.tCubeTiling.Ka),
        static_cast<int64_t>(Blaze::Gemm::MXFP_DIVISOR_SIZE)) * Blaze::Gemm::MXFP_MULTI_BASE_SIZE;

    Params params = {
        {tilingData.matMulTilingData.tCubeTiling.M, tilingData.matMulTilingData.tCubeTiling.N,
         tilingData.matMulTilingData.tCubeTiling.Ka, tilingData.cBatchDimAll,
         tilingData.batchSplitFactor},
        {aGM, bGM, cGM, nullptr, x1ScaleGM, x2ScaleGM},
        {tilingData.kL1, scaleKLen, tilingData.l1BufferNum},
        {tilingData.mL1, tilingData.nL1, tilingData.kL1,
         static_cast<uint32_t>(tilingData.matMulTilingData.tCubeTiling.baseM),
         static_cast<uint32_t>(tilingData.matMulTilingData.tCubeTiling.baseN),
         static_cast<uint32_t>(tilingData.matMulTilingData.tCubeTiling.baseK), tilingData.matMulTilingData.mTailCnt,
         tilingData.matMulTilingData.nTailCnt, tilingData.matMulTilingData.mBaseTailSplitCnt,
         tilingData.matMulTilingData.nBaseTailSplitCnt, tilingData.matMulTilingData.mTailMain,
         tilingData.matMulTilingData.nTailMain, static_cast<uint8_t>(tilingData.matMulTilingData.mmadParam),
         static_cast<uint32_t>(tilingData.matMulTilingData.l2CacheDisable), tilingData.sliceM, tilingData.srcNdStride,
         tilingData.innerBatch},
        static_cast<uint32_t>(tilingData.matMulTilingData.tCubeTiling.baseM),
        static_cast<uint32_t>(tilingData.matMulTilingData.tCubeTiling.baseN),
        static_cast<uint32_t>(tilingData.matMulTilingData.tCubeTiling.baseK),
        static_cast<uint8_t>(tilingData.matMulTilingData.tCubeTiling.dbL0C)};
    MatmulKernel mm;
    mm(params);
}

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class A_LAYOUT, class B_LAYOUT, class C_LAYOUT,
          uint64_t PERM_X1 = 0>
__aicore__ inline void TQBMMTensorKernelCube(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR x2ScaleGM, GM_ADDR cGM,
                                             const BatchMatMulV3TilingData& tilingData)
{
    using AType = A_TYPE;
    using BType = B_TYPE;
    using X2ScaleType = uint64_t;
    using BiasType = BIAS_TYPE;
    using OutType = C_TYPE;

    using LayoutA = A_LAYOUT;
    using LayoutB = B_LAYOUT;
    using LayoutC = C_LAYOUT;
    using LayoutBias = LayoutC;

    using BTypeTuple = AscendC::Std::tuple<BType, X2ScaleType>;
    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t, int64_t>;

    static constexpr bool isNDFormat = !(Blaze::Gemm::IsWeightNz<LayoutB>::value);
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerMatmulBasic<ProblemShape, 0, false, isNDFormat>;

    using DispatchPolicy =
        Blaze::Gemm::MatmulWithScaleFixpipeQuant<0, false, Blaze::Gemm::KernelMmadMultiBlockTQBMM_Cube>;
    using BlockMmad =
        Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, LayoutA, BTypeTuple, LayoutB, OutType, LayoutC, BiasType,
                                      LayoutBias>;
    using BlockEpilogue = Blaze::Gemm::Block::BlockEpilogueEmpty;

    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;

    Params params = {
        {tilingData.matMulTilingData.tCubeTiling.M, tilingData.matMulTilingData.tCubeTiling.N,
         tilingData.matMulTilingData.tCubeTiling.Ka, tilingData.cBatchDimAll,
         tilingData.batchSplitFactor},
        {aGM, bGM, cGM, nullptr, nullptr, x2ScaleGM},
        {tilingData.mL1, tilingData.nL1, tilingData.kL1,
         static_cast<uint32_t>(tilingData.matMulTilingData.tCubeTiling.baseM),
         static_cast<uint32_t>(tilingData.matMulTilingData.tCubeTiling.baseN),
         static_cast<uint32_t>(tilingData.matMulTilingData.tCubeTiling.baseK), tilingData.matMulTilingData.mTailCnt,
         tilingData.matMulTilingData.nTailCnt, tilingData.matMulTilingData.mBaseTailSplitCnt,
         tilingData.matMulTilingData.nBaseTailSplitCnt, tilingData.matMulTilingData.mTailMain,
         tilingData.matMulTilingData.nTailMain, static_cast<uint8_t>(tilingData.matMulTilingData.mmadParam),
         static_cast<uint32_t>(tilingData.matMulTilingData.l2CacheDisable), tilingData.sliceM, tilingData.srcNdStride,
         tilingData.innerBatch},
        static_cast<uint32_t>(tilingData.matMulTilingData.tCubeTiling.baseM),
        static_cast<uint32_t>(tilingData.matMulTilingData.tCubeTiling.baseN),
        static_cast<uint32_t>(tilingData.matMulTilingData.tCubeTiling.baseK),
        tilingData.kL1,
        tilingData.nL1,
        tilingData.l1BufferNum,
        0,
        static_cast<uint8_t>(tilingData.matMulTilingData.tCubeTiling.dbL0C)};
    MatmulKernel mm;
    mm(params);
}

template <class A_TYPE, class B_TYPE, class SCALE_TYPE, class BIAS_TYPE, class PT_SCALE_TYPE, class C_TYPE,
          class A_LAYOUT, class B_LAYOUT, class C_LAYOUT, uint64_t PERM_X1 = 0>
__aicore__ inline void TQBMMTensorKernelMix(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR x1ScaleGM, GM_ADDR x2ScaleGM,
                                            GM_ADDR cGM, const BatchMatMulV3TilingData& tilingData)
{
    using AType = A_TYPE;
    using BType = B_TYPE;
    using ScaleType = SCALE_TYPE;
    using BiasType = BIAS_TYPE;
    using OutType = C_TYPE;
    using L0CType = int32_t;

    using LayoutA = A_LAYOUT;
    using LayoutB = B_LAYOUT;
    using LayoutC = C_LAYOUT;
    using LayoutBias = LayoutC;

    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t, int64_t>;

    static constexpr bool isNDFormat = !(Blaze::Gemm::IsWeightNz<LayoutB>::value);
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerMatmulBasic<ProblemShape, 0, false, isNDFormat>;

    using DispatchPolicy = Blaze::Gemm::MatmulWithScaleMix<0, false, Blaze::Gemm::KernelMmadMultiBlockTQBMM_Mix>;
    using BlockMmad =
        Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, LayoutA, BType, LayoutB, L0CType, LayoutC, BiasType,
                                      LayoutBias>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueDequant<OutType, BiasType, ScaleType, PT_SCALE_TYPE, L0CType>;

    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;

    Params params = {
        {tilingData.matMulTilingData.tCubeTiling.M, tilingData.matMulTilingData.tCubeTiling.N,
         tilingData.matMulTilingData.tCubeTiling.Ka, tilingData.cBatchDimAll,
         tilingData.batchSplitFactor},
        {aGM, bGM, nullptr, nullptr, x1ScaleGM, x2ScaleGM},
        {},
        {tilingData.mL1, tilingData.nL1, tilingData.kL1,
         static_cast<uint32_t>(tilingData.matMulTilingData.tCubeTiling.baseM),
         static_cast<uint32_t>(tilingData.matMulTilingData.tCubeTiling.baseN),
         static_cast<uint32_t>(tilingData.matMulTilingData.tCubeTiling.baseK), tilingData.matMulTilingData.mTailCnt,
         tilingData.matMulTilingData.nTailCnt, tilingData.matMulTilingData.mBaseTailSplitCnt,
         tilingData.matMulTilingData.nBaseTailSplitCnt, tilingData.matMulTilingData.mTailMain,
         tilingData.matMulTilingData.nTailMain, static_cast<uint8_t>(tilingData.matMulTilingData.mmadParam),
         static_cast<uint32_t>(tilingData.matMulTilingData.l2CacheDisable), tilingData.sliceM, tilingData.srcNdStride,
         tilingData.innerBatch},
        static_cast<uint32_t>(tilingData.matMulTilingData.tCubeTiling.baseM),
        static_cast<uint32_t>(tilingData.matMulTilingData.tCubeTiling.baseN),
        static_cast<uint32_t>(tilingData.matMulTilingData.tCubeTiling.baseK),
        tilingData.kL1,
        tilingData.nL1,
        tilingData.l1BufferNum,
        0,
        static_cast<uint8_t>(tilingData.matMulTilingData.tCubeTiling.dbL0C)};
    MatmulKernel mm;
    mm(params);
}

} // namespace TransposeQuantBatchMatMulAdvanced
#endif
