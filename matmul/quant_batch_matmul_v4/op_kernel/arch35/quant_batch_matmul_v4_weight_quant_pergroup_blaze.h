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
#include "quant_batch_matmul_v4_tiling_data_apt.h"

namespace QuantBatchMatmulV4 {
namespace Arch35 {

template <bool IS_TRANS_A, bool IS_TRANS_B, bool IS_WEIGHT_NZ>
__aicore__ inline void InvokeWeightQuantPergroupBlaze(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1_scale, GM_ADDR x2_scale, GM_ADDR y_scale, GM_ADDR x1_offset,
    GM_ADDR x2_offset, GM_ADDR y_offset, GM_ADDR y, GM_ADDR workspace, const GM_ADDR tiling)
{
    using BlockMmadType = QuantBatchMatmulV4PerChannelKernel<DTYPE_X1, DTYPE_X2, DTYPE_BIAS, DTYPE_Y, IS_TRANS_A,
                                                              IS_TRANS_B, false, QuantType::PER_GROUP, DTYPE_Y,
                                                              IS_WEIGHT_NZ>;
    using KernelImpl = Blaze::Gemm::Kernel::GemmUniversal<int, BlockMmadType, void, int>;
    typename KernelImpl::Params params;
    params.x1 = x1;
    params.x2 = x2;
    params.bias = bias;
    params.x1Scale = x1_scale;
    params.x2Scale = x2_scale;
    params.yScale = y_scale;
    params.x1Offset = x1_offset;
    params.x2Offset = x2_offset;
    params.yOffset = y_offset;
    params.y = y;
    params.workspace = workspace;
    params.tiling = tiling;
    KernelImpl kernel;
    kernel(params);
}

} // namespace Arch35
} // namespace QuantBatchMatmulV4
