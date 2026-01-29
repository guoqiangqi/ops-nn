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
 * \file avg_pool_v2_grad.cpp
 * \brief avg_pool_v2_grad implied
 */

#include <cstdint>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch35/avg_pool_v2_grad_nchw_kernel.h"
#include "arch35/avg_pool_v2_grad_tiling_data.h"
#include "arch35/avg_pool_v2_grad_tiling_key.h"

using namespace AvgPoolV2Grad;
using namespace AvgPoolV2GradNCHWNameSpace;

template <
    uint32_t format, uint32_t isInt32Meet, uint32_t isPad, uint32_t isCheckRange, uint32_t countIncludePad,
    uint32_t hasDivsor, uint32_t schMode>
__global__ __aicore__ void avg_pool_v2_grad(
    GM_ADDR orig_input_shape, GM_ADDR input_grad, GM_ADDR out_grad, GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::TPipe pipeBase;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(AvgPoolV2GradTilingData);
    if constexpr (schMode == TPL_NCHW_KERNEL) {
        REGISTER_TILING_FOR_TILINGKEY("schMode == TPL_NCHW_KERNEL", AvgPoolV2GradNCHWTilingData);
        if constexpr (isInt32Meet == 1) {
            GET_TILING_DATA_WITH_STRUCT(AvgPoolV2GradNCHWTilingData, tilingDataIn, tiling);
            AvgPoolV2GradNCHWKernel<DTYPE_INPUT_GRAD, int32_t, isPad, hasDivsor, isCheckRange, countIncludePad> op;
            op.Init(input_grad, out_grad, pipeBase, tilingDataIn);
            op.Process();
        } else {
            GET_TILING_DATA_WITH_STRUCT(AvgPoolV2GradNCHWTilingData, tilingDataIn, tiling);
            AvgPoolV2GradNCHWKernel<DTYPE_INPUT_GRAD, int64_t, isPad, hasDivsor, isCheckRange, countIncludePad> op;
            op.Init(input_grad, out_grad, pipeBase, tilingDataIn);
            op.Process();
        }
    }
}