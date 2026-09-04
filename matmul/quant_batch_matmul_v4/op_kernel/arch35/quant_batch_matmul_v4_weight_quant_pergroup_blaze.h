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
 * \file quant_batch_matmul_v4_weight_quant_pergroup_blaze.h
 * \brief T-CG per-group weight dequant kernel entry via blaze GemmUniversal.
 */

#pragma once

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

#include "blaze/gemm/kernel/kernel_qbmm_v4_pergroup.h"
#include "blaze/gemm/utils/layout_utils.h"
#include "quant_batch_matmul_v4_tiling_data_apt.h"

namespace QuantBatchMatmulV4 {
namespace Arch35 {

template <bool IS_TRANS_A, bool IS_TRANS_B, bool IS_WEIGHT_NZ>
__aicore__ inline void InvokeWeightQuantPergroupBlaze(
    GM_ADDR x1, GM_ADDR x2, [[maybe_unused]] GM_ADDR bias, [[maybe_unused]] GM_ADDR x1_scale, GM_ADDR x2_scale,
    GM_ADDR y_scale, [[maybe_unused]] GM_ADDR x1_offset, [[maybe_unused]] GM_ADDR x2_offset,
    [[maybe_unused]] GM_ADDR y_offset, GM_ADDR y, GM_ADDR workspace, const GM_ADDR tiling)
{
    using LayoutA = AscendC::Te::NDExtLayoutPtn;
    using LayoutC = AscendC::Te::NDExtLayoutPtn;
    using LayoutBias = AscendC::Te::NDExtLayoutPtn;
    using LayoutB = AscendC::Std::conditional_t<IS_WEIGHT_NZ, AscendC::Te::NZLayoutPtn,
                                                AscendC::Te::DNExtLayoutPtn>;
    using BTypeTuple = AscendC::Std::tuple<DTYPE_X2, DTYPE_Y>;
    using BlockMmadType = Blaze::Gemm::Block::BlockMmad<Blaze::Gemm::MatmulWithWeightQuantPergroup, DTYPE_X1, LayoutA,
                                                        BTypeTuple, LayoutB, DTYPE_Y, LayoutC, DTYPE_BIAS, LayoutBias>;
    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t>;
    using BlockSchedulerType = Blaze::Gemm::Block::BlockSchedulerPergroup<ProblemShape, LayoutB, DTYPE_X1>;
    using KernelImpl = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmadType, void, BlockSchedulerType>;

    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA_WITH_STRUCT(qbmmv4_tiling::QuantBatchMatmulV4TilingDataParams, tilingDataIn, tiling);

    const auto& matmulTiling = tilingDataIn.matmulTiling;
    typename KernelImpl::Params params;
    params.problemShape = AscendC::Te::MakeShape(static_cast<int64_t>(tilingDataIn.mSize),
                                                 static_cast<int64_t>(tilingDataIn.nSize),
                                                 static_cast<int64_t>(tilingDataIn.kSize));
    params.workspace = workspace;
    params.schedulerParams.cubeNumBlocksM = tilingDataIn.cubeNumBlocksM;
    params.schedulerParams.cubeNumBlocksN = tilingDataIn.cubeNumBlocksN;
    params.schedulerParams.baseM = matmulTiling.baseM;
    params.schedulerParams.baseN = matmulTiling.baseN;
    params.schedulerParams.iterateOrder = matmulTiling.iterateOrder;
    auto& mmadParams = params.mmadParams;
    mmadParams.aGmAddr = x1;
    mmadParams.cGmAddr = y;
    mmadParams.yScaleGmAddr = y_scale;
    mmadParams.l1TileShape = AscendC::Te::MakeShape(
        static_cast<int64_t>(matmulTiling.stepM) * matmulTiling.baseM,
        static_cast<int64_t>(matmulTiling.stepN) * matmulTiling.baseN,
        static_cast<int64_t>(matmulTiling.stepKa) * matmulTiling.baseK,
        static_cast<int64_t>(matmulTiling.stepKb) * matmulTiling.baseK);
    mmadParams.l0TileShape = AscendC::Te::MakeShape(static_cast<int64_t>(matmulTiling.baseM),
                                                    static_cast<int64_t>(matmulTiling.baseN),
                                                    static_cast<int64_t>(matmulTiling.baseK));
    mmadParams.vecCoreParallel = tilingDataIn.vecCoreParallel;
    mmadParams.AL1Pingpong = tilingDataIn.AL1Pingpong;
    mmadParams.BL1Pingpong = tilingDataIn.BL1Pingpong;
    mmadParams.dbL0C = matmulTiling.dbL0C;
    auto& prologueParams = params.prologueParams;
    prologueParams.bGmAddr = x2;
    prologueParams.scaleBGmAddr = x2_scale;
    prologueParams.groupSize = tilingDataIn.groupSize;
    prologueParams.nBubSize = tilingDataIn.nBubSize;
    prologueParams.kBubSize = tilingDataIn.kBubSize;

    KernelImpl kernel;
    kernel(params);
}

} // namespace Arch35
} // namespace QuantBatchMatmulV4
