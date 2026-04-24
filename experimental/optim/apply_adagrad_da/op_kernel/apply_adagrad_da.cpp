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
 * \file apply_adagrad_da_apt.cpp
 * \brief ApplyAdagradDA Kernel 入口（迭代一：fp32 单 TilingKey）
 *
 * 输入  (4 tensor): var, ga, gsa, grad
 * 输出  (3 tensor): var_out, ga_out, gsa_out
 * Attr  (4)       : lr, l1, l2, global_step  (Host Tiling 写入 TilingData)
 */

#include "kernel_operator.h"
#include "apply_adagrad_da.h"

template <typename D_T_VAR>
__global__ __aicore__ void apply_adagrad_da(
    GM_ADDR var, GM_ADDR ga, GM_ADDR gsa, GM_ADDR grad,
    GM_ADDR var_out, GM_ADDR ga_out, GM_ADDR gsa_out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    REGISTER_TILING_DEFAULT(ApplyAdagradDaTilingData);
    GET_TILING_DATA_WITH_STRUCT(ApplyAdagradDaTilingData, tilingData, tiling);

    if constexpr (std::is_same_v<D_T_VAR, float>) {
        NsApplyAdagradDA::ApplyAdagradDAFp32<float> op;
        op.Init(var, ga, gsa, grad, var_out, ga_out, gsa_out, &tilingData);
        op.Process();
    } else {
        // half / bfloat16_t —— Cast 到 fp32 计算后 Cast 回 T
        NsApplyAdagradDA::ApplyAdagradDACast<D_T_VAR> op;
        op.Init(var, ga, gsa, grad, var_out, ga_out, gsa_out, &tilingData);
        op.Process();
    }
}
