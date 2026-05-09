/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file fused_mul_apply_keras_momentum.cpp
 * \brief FusedMulApplyKerasMomentum kernel entry
 *
 * Inputs (6 tensors): var, accum, lr (scalar), x1, momentum (scalar), x2 (scalar)
 * Outputs (2 tensors): var_out, accum_out
 *
 * D_T_VAR is bound from the var dtype via tiling key:
 *   - C_DT_FLOAT   -> FusedMulApplyKerasMomentumFp32<float>
 *   - C_DT_FLOAT16 -> FusedMulApplyKerasMomentumCast<half>
 *   - C_DT_BF16    -> FusedMulApplyKerasMomentumCast<bfloat16_t>
 */

#include "kernel_operator.h"
#include "fused_mul_apply_keras_momentum.h"

template <typename D_T_VAR>
__global__ __aicore__ void fused_mul_apply_keras_momentum(
    GM_ADDR var, GM_ADDR accum, GM_ADDR lr, GM_ADDR x1, GM_ADDR momentum, GM_ADDR x2,
    GM_ADDR var_out, GM_ADDR accum_out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    REGISTER_TILING_DEFAULT(FusedMulApplyKerasMomentumTilingData);
    GET_TILING_DATA_WITH_STRUCT(FusedMulApplyKerasMomentumTilingData, tilingData, tiling);

    if constexpr (std::is_same_v<D_T_VAR, float>) {
        NsFusedMulApplyKerasMomentum::FusedMulApplyKerasMomentumFp32<float> op;
        op.Init(var, accum, lr, x1, momentum, x2, var_out, accum_out, &tilingData);
        op.Process();
    } else {
        NsFusedMulApplyKerasMomentum::FusedMulApplyKerasMomentumCast<D_T_VAR> op;
        op.Init(var, accum, lr, x1, momentum, x2, var_out, accum_out, &tilingData);
        op.Process();
    }
}
