/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "blaze/epilogue/block/block_epilogue_elementwise.h"
#include "blaze/epilogue/fusion/fusion_add.h"
#include "blaze/gemm/block/block_mmad_fused_basic.h"
#include "blaze/gemm/block/block_scheduler_matmul_basic.h"
#include "blaze/gemm/kernel/kernel_fused_basic.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "fused_mat_mul_tiling_data.h"

namespace MatmulV3Advanced {

template <
    class AType_, class BType_, class OutType_, class BiasType_, class LayoutA_, class LayoutB_, class LayoutC_>
__aicore__ inline void FusedMatMulBasicBlaze(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR yGM, GM_ADDR x3GM,
    const MatMulV3BasicTilingData& tilingData, int64_t batch = 0)
{
    static_assert(AscendC::Std::is_same_v<AType_, half>, "The selected Blaze key only supports FP16 A");
    static_assert(AscendC::Std::is_same_v<BType_, half>, "The selected Blaze key only supports FP16 B");
    static_assert(AscendC::Std::is_same_v<BiasType_, half>, "The selected Blaze key only supports FP16 bias");
    static_assert(AscendC::Std::is_same_v<OutType_, half>, "The selected Blaze key only supports FP16 output");
    static_assert(AscendC::Std::is_same_v<LayoutA_, layout::RowMajor>, "The selected Blaze key requires NN A");
    static_assert(AscendC::Std::is_same_v<LayoutB_, layout::RowMajor>, "The selected Blaze key requires NN B");
    static_assert(AscendC::Std::is_same_v<LayoutC_, layout::RowMajor>, "The selected Blaze key requires ND output");
    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>;
    using BlazeLayoutA = AscendC::Te::NDExtLayoutPtn;
    using BlazeLayoutB = AscendC::Te::NDExtLayoutPtn;
    using BlazeLayoutC = AscendC::Te::NDExtLayoutPtn;
    static constexpr bool IS_ND_FORMAT = true;
    static constexpr bool IS_FP32 = false;
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerMatmulBasic<
        ProblemShape, MAT_MUL_NO_FULL_LOAD, IS_FP32, IS_ND_FORMAT>;
    using DispatchPolicy = Blaze::Gemm::MatmulMultiBlockFusedBasic<
        MAT_MUL_NO_FULL_LOAD, OP_TYPE_ADD, Blaze::Gemm::KernelMmadMultiBlockFusedBasic>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<
        DispatchPolicy, AType_, BlazeLayoutA, BType_, BlazeLayoutB, OutType_, BlazeLayoutC,
        BiasType_, BlazeLayoutC>;
    using FusionOp = Blaze::Epilogue::Fusion::FusionAdd<OutType_, OutType_>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueElementwise<OutType_, OutType_, FusionOp>;
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<
        ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;

    Params params = {
        {tilingData.m, tilingData.n, tilingData.k, batch},
        {aGM, bGM, yGM, biasGM, nullptr, nullptr, tilingData.mL1, tilingData.nL1, tilingData.kL1,
         tilingData.baseM, tilingData.baseN, tilingData.baseK, tilingData.l1BufferNum, tilingData.l0cDB},
        {yGM, {x3GM}},
        {tilingData.mL1, tilingData.nL1, tilingData.kL1, tilingData.baseM, tilingData.baseN,
         tilingData.baseK, tilingData.mTailCnt, tilingData.nTailCnt, tilingData.mBaseTailSplitCnt,
         tilingData.nBaseTailSplitCnt, tilingData.mTailMain, tilingData.nTailMain, tilingData.isHf32,
         static_cast<uint32_t>(tilingData.l2CacheDisable), tilingData.sliceM, tilingData.srcNdStride,
         tilingData.innerBatch}};
    MatmulKernel mm;
    mm(params);
}

} // namespace MatmulV3Advanced
