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
 * \file muon_bmm_scale_add_asw_basic.h
 * \brief Blaze assembly for BF16 MuonBmmScaleAdd on DAV_3510.
 */

#pragma once

#include "blaze/epilogue/block/block_epilogue_muon_bmm_scale_add.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/block/block_scheduler_matmul_basic.h"
#include "blaze/gemm/kernel/kernel_muon_bmm_scale_add.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "matmul/mat_mul_v3/op_kernel/arch35/mat_mul_tiling_data.h"

namespace FusedMatMulAdvanced {

template <bool HasAlpha_, bool HasBeta_>
__aicore__ inline void MuonBmmScaleAddAswBasicKernel(
    GM_ADDR x1Gm, GM_ADDR x2Gm, GM_ADDR biasGm, GM_ADDR alphaGm, GM_ADDR betaGm, GM_ADDR yGm,
    GM_ADDR workspaceGm, const BatchMatMulV3BasicTilingData& tilingData)
{
    using ElementType = bfloat16_t;
    using AccType = float;
    using Layout = AscendC::Te::NDExtLayoutPtn;
    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>;
    using DispatchPolicy = Blaze::Gemm::MatmulMultiBlockFullLoadOrFixpipe<
        Blaze::Gemm::ND_ALIG_1V2_FIXPIPE, Blaze::Gemm::NONE_FULL_LOAD_MODE, 0,
        Blaze::Gemm::KernelMmadMuonBmmScaleAdd>;
    using BlockScheduler =
        Blaze::Gemm::Block::BlockSchedulerMatmulBasic<ProblemShape, Blaze::Gemm::NONE_FULL_LOAD_MODE, false, true>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<
        DispatchPolicy, ElementType, Layout, ElementType, Layout, AccType, Layout, ElementType, Layout>;
    using BlockEpilogue =
        Blaze::Epilogue::Block::BlockEpilogueMuonBmmScaleAdd<HasBeta_, HasAlpha_>;
    using Kernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;

    const auto& matmulTiling = tilingData.matMulTilingData;
    typename Kernel::Params params = {
        {matmulTiling.m, matmulTiling.n, matmulTiling.k, tilingData.batchDimAll},
        {x1Gm, x2Gm, nullptr, nullptr, nullptr, workspaceGm, matmulTiling.k, matmulTiling.mL1, matmulTiling.nL1,
         matmulTiling.kL1, matmulTiling.baseM, matmulTiling.baseN, matmulTiling.baseK,
         matmulTiling.l1BufferNum, matmulTiling.l0cDB, 1, 1},
        {biasGm, yGm, alphaGm, betaGm},
        {matmulTiling.mL1, matmulTiling.nL1, matmulTiling.kL1, matmulTiling.baseM, matmulTiling.baseN,
         matmulTiling.baseK, matmulTiling.mTailCnt, matmulTiling.nTailCnt, matmulTiling.mBaseTailSplitCnt,
         matmulTiling.nBaseTailSplitCnt, matmulTiling.mTailMain, matmulTiling.nTailMain, matmulTiling.isHf32,
         static_cast<uint32_t>(matmulTiling.l2CacheDisable), matmulTiling.sliceM, matmulTiling.srcNdStride,
         matmulTiling.innerBatch}};

    Kernel kernel;
    kernel(params);
}

} // namespace FusedMatMulAdvanced
