/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file clamped_swiglu_grad.cpp
 * \brief ClampedSwigluGrad kernel entry (arch35, Ascend950/DAV_3510)
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clamped_swiglu_grad_tiling_key.h"
#include "arch35/clamped_swiglu_grad.hpp"
#include "arch35/clamped_swiglu_grad_simt.h"

using namespace AscendC;
using namespace ClampedSwigluGradOps;

template <
    uint64_t SCHMODE = TPL_REGBASE_KERNEL, uint64_t HAS_CLAMP = 0, uint64_t IS_WEIGHT = 0, uint64_t IS_Y_ORIGIN = 0,
    uint64_t IS_GROUP_INDEX = 0, typename DTYPE = bfloat16_t>
__global__ __aicore__ void clamped_swiglu_grad(
    GM_ADDR grad_output, GM_ADDR x, GM_ADDR weight, GM_ADDR y_origin, GM_ADDR group_index, GM_ADDR grad_x,
    GM_ADDR grad_weight, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(ClampedSwigluGradTilingData);
    AscendC::printf("11111111111111111");
    if constexpr (SCHMODE == TPL_SIMT_KERNEL) {
        GET_TILING_DATA_WITH_STRUCT(ClampedSwigluGradTilingData, tilingData, tiling);
        ClampedSwigluGradSimt<DTYPE, HAS_CLAMP, IS_WEIGHT, IS_GROUP_INDEX> op;
        op.Init(grad_output, x, weight, y_origin, group_index, grad_x, grad_weight, workspace, &tilingData);
        op.Process();
    } else if constexpr (SCHMODE == TPL_REGBASE_KERNEL) {
        GET_TILING_DATA_WITH_STRUCT(ClampedSwigluGradTilingData, tilingData, tiling);
        ClampedSwigluGradBase<DTYPE, HAS_CLAMP, IS_WEIGHT, IS_Y_ORIGIN, IS_GROUP_INDEX> op;
        op.Init(grad_output, x, weight, y_origin, group_index, grad_x, grad_weight, workspace, &tilingData);
        op.Process();
    }
}