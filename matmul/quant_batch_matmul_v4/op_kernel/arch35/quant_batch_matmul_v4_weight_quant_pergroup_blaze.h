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
    GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1_scale, GM_ADDR x2_scale, GM_ADDR y_scale, GM_ADDR x1_offset,
    GM_ADDR x2_offset, GM_ADDR y_offset, GM_ADDR y, GM_ADDR workspace, const GM_ADDR tiling)
{
    using LayoutA = AscendC::Te::NDExtLayoutPtn;
    using LayoutC = AscendC::Te::NDExtLayoutPtn;
    using LayoutBias = AscendC::Te::NDExtLayoutPtn;
    using LayoutB = AscendC::Std::conditional_t<IS_WEIGHT_NZ, AscendC::Te::NZLayoutPtn,
                                                AscendC::Te::DNExtLayoutPtn>;
    using BTypeTuple = AscendC::Std::tuple<DTYPE_X2, DTYPE_Y>;
    using BlockMmadType = Blaze::Gemm::Block::BlockMmad<Blaze::Gemm::MatmulWithWeightQuantPergroup, DTYPE_X1, LayoutA,
                                                        BTypeTuple, LayoutB, DTYPE_Y, LayoutC, DTYPE_BIAS, LayoutBias>;
    using KernelImpl = Blaze::Gemm::Kernel::GemmUniversal<int, BlockMmadType, void, int>;

    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA_WITH_STRUCT(qbmmv4_tiling::QuantBatchMatmulV4TilingDataParams, tilingDataIn, tiling);

    typename KernelImpl::Params params;
    auto& mmadParams = params.mmadParams;
    mmadParams.x1 = x1;
    mmadParams.x2 = x2;
    mmadParams.bias = bias;
    mmadParams.x1Scale = x1_scale;
    mmadParams.x2Scale = x2_scale;
    mmadParams.yScale = y_scale;
    mmadParams.x1Offset = x1_offset;
    mmadParams.x2Offset = x2_offset;
    mmadParams.yOffset = y_offset;
    mmadParams.y = y;
    mmadParams.workspace = workspace;
    mmadParams.cubeNumBlocksN = tilingDataIn.cubeNumBlocksN;
    mmadParams.cubeNumBlocksM = tilingDataIn.cubeNumBlocksM;
    mmadParams.vecCoreParallel = tilingDataIn.vecCoreParallel;
    mmadParams.AL1Pingpong = tilingDataIn.AL1Pingpong;
    mmadParams.BL1Pingpong = tilingDataIn.BL1Pingpong;
    mmadParams.kSize = tilingDataIn.kSize;
    mmadParams.nSize = tilingDataIn.nSize;
    mmadParams.mSize = tilingDataIn.mSize;
    mmadParams.groupSize = tilingDataIn.groupSize;
    mmadParams.nBubSize = tilingDataIn.nBubSize;
    mmadParams.kBubSize = tilingDataIn.kBubSize;
    mmadParams.baseM = tilingDataIn.matmulTiling.baseM;
    mmadParams.baseN = tilingDataIn.matmulTiling.baseN;
    mmadParams.baseK = tilingDataIn.matmulTiling.baseK;
    mmadParams.stepM = tilingDataIn.matmulTiling.stepM;
    mmadParams.stepN = tilingDataIn.matmulTiling.stepN;
    mmadParams.stepKa = tilingDataIn.matmulTiling.stepKa;
    mmadParams.stepKb = tilingDataIn.matmulTiling.stepKb;
    mmadParams.Ka = tilingDataIn.matmulTiling.Ka;
    mmadParams.M = tilingDataIn.matmulTiling.M;
    mmadParams.dbL0C = tilingDataIn.matmulTiling.dbL0C;
    mmadParams.isBias = tilingDataIn.matmulTiling.isBias;
    mmadParams.iterateOrder = tilingDataIn.matmulTiling.iterateOrder;

    KernelImpl kernel;
    kernel(params);
}

} // namespace Arch35
} // namespace QuantBatchMatmulV4
