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
 * \file apply_adam_v2_apt.cpp
 * \brief Apply Adam V2 optimization algorithm to update variables
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch35/apply_adam_v2_dag.h"
#include "arch35/apply_adam_v2_tiling_struct.h"
#include "atvoss/elewise/elewise_sch.h"
#include "atvoss/util/dfx.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void apply_adam_v2(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR lr, GM_ADDR beta1, GM_ADDR beta2,
    GM_ADDR epsilon, GM_ADDR grad, GM_ADDR max_grad_norm, GM_ADDR global_grad_norm,
    GM_ADDR weight_decay, GM_ADDR step_size,
    GM_ADDR var_out, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ApplyAdamV2TilingData);
    GET_TILING_DATA_WITH_STRUCT(ApplyAdamV2TilingData, tilingData, tiling);

    if (GetBlockIdx() >= tilingData.baseTiling.blockNum) {
        return;
    }
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;

    if (TILING_KEY_IS(101UL)) {
        if (tilingData.adamMode == 0) {
            ElementwiseSch<0UL, ApplyAdamV2DagAdam<half>::OpDag> sch(&(tilingData.baseTiling), &pipe);
            sch.template SetVar<float, 0>(tilingData.globalGradNormReciprocal);
            sch.template SetVar<float, 1>(tilingData.weightDecayTerm);
            sch.Init(var, m, v, lr, beta1, beta2, epsilon, grad, max_grad_norm,
                     global_grad_norm, weight_decay, step_size, var_out, m, v);
            sch.Process();
        } else {
            ElementwiseSch<0UL, ApplyAdamV2DagMbart<half>::OpDag> sch(&(tilingData.baseTiling), &pipe);
            sch.template SetVar<float, 1>(tilingData.weightDecayTerm);
            sch.Init(var, m, v, lr, beta1, beta2, epsilon, grad, max_grad_norm,
                     global_grad_norm, weight_decay, step_size, var_out, m, v);
            sch.Process();
        }
    } else if (TILING_KEY_IS(102UL)) {
        if (tilingData.adamMode == 0) {
            ElementwiseSch<0UL, ApplyAdamV2DagAdam<bfloat16_t>::OpDag> sch(&(tilingData.baseTiling), &pipe);
            sch.template SetVar<float, 0>(tilingData.globalGradNormReciprocal);
            sch.template SetVar<float, 1>(tilingData.weightDecayTerm);
            sch.Init(var, m, v, lr, beta1, beta2, epsilon, grad, max_grad_norm,
                     global_grad_norm, weight_decay, step_size, var_out, m, v);
            sch.Process();
        } else {
            ElementwiseSch<0UL, ApplyAdamV2DagMbart<bfloat16_t>::OpDag> sch(&(tilingData.baseTiling), &pipe);
            sch.template SetVar<float, 1>(tilingData.weightDecayTerm);
            sch.Init(var, m, v, lr, beta1, beta2, epsilon, grad, max_grad_norm,
                     global_grad_norm, weight_decay, step_size, var_out, m, v);
            sch.Process();
        }
    } else if (TILING_KEY_IS(103UL)) {
        if (tilingData.adamMode == 0) {
            ElementwiseSch<0UL, ApplyAdamV2DagAdam<float>::OpDag> sch(&(tilingData.baseTiling), &pipe);
            sch.template SetVar<float, 0>(tilingData.globalGradNormReciprocal);
            sch.template SetVar<float, 1>(tilingData.weightDecayTerm);
            sch.Init(var, m, v, lr, beta1, beta2, epsilon, grad, max_grad_norm,
                     global_grad_norm, weight_decay, step_size, var_out, m, v);
            sch.Process();
        } else {
            ElementwiseSch<0UL, ApplyAdamV2DagMbart<float>::OpDag> sch(&(tilingData.baseTiling), &pipe);
            sch.template SetVar<float, 1>(tilingData.weightDecayTerm);
            sch.Init(var, m, v, lr, beta1, beta2, epsilon, grad, max_grad_norm,
                     global_grad_norm, weight_decay, step_size, var_out, m, v);
            sch.Process();
        }
    }

    return;
}
