/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file clamped_swiglu_grad.cpp
 * \brief ClampedSwigluGrad kernel entry (arch35, Ascend950/DAV_3510)
 *
 * Dual-path dispatch via template parameter schMode (compile-time):
 *   - schMode == TPL_SIMT_KERNEL  (1) -> ClampedSwigluGradSimt (__simt_vf__, for small H)
 *   - schMode == TPL_REGBASE_KERNEL (0) -> ClampedSwigluGradBase (__simd_vf__, for normal H)
 *
 * Template params (96 combinations, with default values for auto-generated wrapper):
 *   schMode        -- 0=RegBase, 1=SIMT
 *   hasClamp       -- 0 or 1
 *   isWeight       -- 0 or 1
 *   isYOrigin      -- 0 or 1 (RegBase: compile-time DwAccum path; SIMT: runtime null check)
 *   isGroupIndex   -- 0 or 1
 *   DType          -- BF16 / FP16 / FP32
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clamped_swiglu_grad_tiling_key.h"
#include "arch35/clamped_swiglu_grad.hpp"
#include "arch35/clamped_swiglu_grad_simt.h"

using namespace AscendC;
using namespace ClampedSwigluGradOps;

template <
    uint64_t schMode = TPL_REGBASE_KERNEL, uint64_t hasClamp = 0, uint64_t isWeight = 0, uint64_t isYOrigin = 0,
    uint64_t isGroupIndex = 0, typename DType = bfloat16_t>
__global__ __aicore__ void clamped_swiglu_grad(
    GM_ADDR grad_output, GM_ADDR x, GM_ADDR weight, GM_ADDR y_origin, GM_ADDR group_index, GM_ADDR grad_x,
    GM_ADDR grad_weight, GM_ADDR workspace, GM_ADDR tiling)
{
    if (g_coreType == AIC) {
        return;
    }
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(ClampedSwigluGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(ClampedSwigluGradTilingData, tilingData, tiling);

    if constexpr (schMode == TPL_SIMT_KERNEL) {
        ClampedSwigluGradSimt<DType, hasClamp, isWeight, isGroupIndex> op;
        op.Init(grad_output, x, weight, y_origin, group_index, grad_x, grad_weight, workspace, &tilingData);
        op.Process();
    } else {
        ClampedSwigluGradBase<DType, hasClamp, isWeight, isYOrigin, isGroupIndex> op;
        op.Init(grad_output, x, weight, y_origin, group_index, grad_x, grad_weight, workspace, &tilingData);
        op.Process();
    }
}