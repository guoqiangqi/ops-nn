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
 * \file quant_batch_matmul_v4_pergroup_tensor_api_blaze.h
 * \brief Blaze assembly for QBMM V4 per-group weight dequant scenario.
 *        Assembles blaze components (BlockMmad, Scheduler, Kernel) from tensor repo.
 */

#pragma once

#include "blaze/gemm/kernel/kernel_qbmm_v4_pergroup.h"
#include "blaze/gemm/block/block_scheduler_qbmm_v4_pergroup.h"
#include "quant_batch_matmul_v4_tiling_data_apt.h"

namespace QuantBatchMatmulV4 {
namespace Arch35 {

template <bool IS_WEIGHT_NZ, bool B_TRANS>
__aicore__ inline void RunPergroupBlaze(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1_scale, GM_ADDR x2_scale, GM_ADDR y_scale,
    GM_ADDR x1_offset, GM_ADDR x2_offset, GM_ADDR y_offset, GM_ADDR y, GM_ADDR workspace,
    const qbmmv4_tiling::QuantBatchMatmulV4TilingDataParams& tilingData)
{
    using AType = DTYPE_X1;
    using BType = DTYPE_X2;
    using CType = DTYPE_Y;
    using BiasType = DTYPE_BIAS;
    using ScaleType = DTYPE_Y;

    using LayoutA = AscendC::Te::NDExtLayoutPtn;
    using LayoutB = AscendC::Std::conditional_t<IS_WEIGHT_NZ, AscendC::Te::ZNLayoutPtn, AscendC::Te::DNExtLayoutPtn>;
    using LayoutC = AscendC::Te::NDExtLayoutPtn;
    using LayoutBias = LayoutC;

    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t>;
    using DispatchPolicy = Blaze::Gemm::MatmulWithWeightQuantPergroup;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, LayoutA, BType, LayoutB, CType, LayoutC,
                                                     BiasType, LayoutBias>;
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerQbmmV4Pergroup<ProblemShape, IS_WEIGHT_NZ, B_TRANS, AType>;
    using KernelImpl = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, void, BlockScheduler>;

    using BlockMmadParams = typename BlockMmad::Params;
    using PrologueParams = typename KernelImpl::PrologueParams;
    using SchedulerParams = typename BlockScheduler::Params;

    const auto& mt = tilingData.matmulTiling;

    BlockMmadParams mmadParams;
    mmadParams.aGmAddr = x1;
    mmadParams.cGmAddr = y;
    mmadParams.biasGmAddr = bias;
    mmadParams.scaleGmAddr = y_scale;
    mmadParams.kSize = tilingData.kSize;
    mmadParams.nSize = tilingData.nSize;
    mmadParams.mSize = tilingData.mSize;
    mmadParams.groupSize = tilingData.groupSize;
    mmadParams.kAL1Size = tilingData.kAL1Size;
    mmadParams.kBL1Size = tilingData.kBL1Size;
    mmadParams.mAL1Size = tilingData.mAL1Size;
    mmadParams.nBL1Size = tilingData.nBL1Size;
    mmadParams.aL1DataSize = tilingData.mAL1Size * tilingData.kAL1Size;
    mmadParams.bL1DataSize = tilingData.nBL1Size * tilingData.kBL1Size;
    mmadParams.AL1Pingpong = tilingData.AL1Pingpong;
    mmadParams.BL1Pingpong = tilingData.BL1Pingpong;
    mmadParams.cubeNumBlocksM = tilingData.cubeNumBlocksM;
    mmadParams.cubeNumBlocksN = tilingData.cubeNumBlocksN;
    mmadParams.matmulTiling = mt;

    PrologueParams prologueParams;
    prologueParams.bGmAddr = x2;
    prologueParams.scaleGmAddr = x2_scale;
    prologueParams.offsetGmAddr = x2_offset;
    prologueParams.nBubSize = tilingData.nBubSize;
    prologueParams.kBubSize = tilingData.kBubSize;
    prologueParams.groupSize = tilingData.groupSize;
    prologueParams.BL1Pingpong = tilingData.BL1Pingpong;
    prologueParams.kSize = tilingData.kSize;
    prologueParams.nSize = tilingData.nSize;
    prologueParams.kAL1Size = tilingData.kAL1Size;
    prologueParams.kBL1Size = tilingData.kBL1Size;
    prologueParams.mAL1Size = tilingData.mAL1Size;
    prologueParams.nBL1Size = tilingData.nBL1Size;
    prologueParams.aL1DataSize = tilingData.mAL1Size * tilingData.kAL1Size;
    prologueParams.bL1DataSize = tilingData.nBL1Size * tilingData.kBL1Size;
    prologueParams.AL1Pingpong = tilingData.AL1Pingpong;
    prologueParams.cubeNumBlocksM = tilingData.cubeNumBlocksM;
    prologueParams.cubeNumBlocksN = tilingData.cubeNumBlocksN;
    prologueParams.matmulTiling = mt;

    SchedulerParams schParams;
    schParams.baseM = mt.baseM;
    schParams.baseN = mt.baseN;
    schParams.cubeNumBlocksM = tilingData.cubeNumBlocksM;
    schParams.cubeNumBlocksN = tilingData.cubeNumBlocksN;

    typename KernelImpl::Params params{
        AscendC::Te::MakeShape(static_cast<int64_t>(tilingData.mSize), static_cast<int64_t>(tilingData.nSize),
                               static_cast<int64_t>(tilingData.kSize)),
        mmadParams,
        prologueParams,
        schParams
    };

    KernelImpl kernel;
    kernel(params);
}

template <bool IS_WEIGHT_NZ, bool B_TRANS>
__aicore__ inline void InvokePergroupBlaze(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1_scale, GM_ADDR x2_scale, GM_ADDR y_scale,
    GM_ADDR x1_offset, GM_ADDR x2_offset, GM_ADDR y_offset, GM_ADDR x2_table, GM_ADDR y, GM_ADDR workspace,
    const GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA_WITH_STRUCT(qbmmv4_tiling::QuantBatchMatmulV4TilingDataParams, tilingDataIn, tiling);
    RunPergroupBlaze<IS_WEIGHT_NZ, B_TRANS>(x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset,
                                             y, workspace, tilingDataIn);
}

} // namespace Arch35
} // namespace QuantBatchMatmulV4
