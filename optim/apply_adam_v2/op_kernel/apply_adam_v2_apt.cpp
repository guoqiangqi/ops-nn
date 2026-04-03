/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch35/apply_adam_v2_dag.h"
#include "arch35/apply_adam_v2_tiling_data.h"
#include "arch35/apply_adam_v2_tiling_key.h"
#include "atvoss/elewise/elewise_sch.h"

using namespace AscendC;
using namespace ApplyAdamV2Op;

extern "C" __global__ __aicore__ void apply_adam_v2(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR lr, GM_ADDR beta1, GM_ADDR beta2, GM_ADDR epsilon,
    GM_ADDR grad, GM_ADDR max_grad_norm, GM_ADDR global_grad_norm, GM_ADDR weight_decay,
    GM_ADDR var_out, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ApplyAdamV2TilingData);
    GET_TILING_DATA_WITH_STRUCT(ApplyAdamV2TilingData, tilingData, tiling);

    if (GetBlockIdx() >= tilingData.elewiseTiling.blockNum) {
        return;
    }
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;

    if (TILING_KEY_IS(TILING_KEY_FP16)) {
        ElementwiseSch<0UL, ApplyAdamV2Dag<half, float>::OpDag> sch(&(tilingData.elewiseTiling), &pipe);
        sch.template SetVar<float, 0>(static_cast<float>(tilingData.gnormReciprocal));
        sch.Init(var, m, v, lr, beta1, beta2, epsilon, grad, max_grad_norm, global_grad_norm, weight_decay,
                 var_out, m, v);
        sch.Process();
    }

    if (TILING_KEY_IS(TILING_KEY_BF16)) {
        ElementwiseSch<0UL, ApplyAdamV2Dag<bfloat16_t, float>::OpDag> sch(&(tilingData.elewiseTiling), &pipe);
        sch.template SetVar<float, 0>(static_cast<float>(tilingData.gnormReciprocal));
        sch.Init(var, m, v, lr, beta1, beta2, epsilon, grad, max_grad_norm, global_grad_norm, weight_decay,
                 var_out, m, v);
        sch.Process();
    }

    if (TILING_KEY_IS(TILING_KEY_FP32)) {
        ElementwiseSch<0UL, ApplyAdamV2Dag<float, float>::OpDag> sch(&(tilingData.elewiseTiling), &pipe);
        sch.template SetVar<float, 0>(static_cast<float>(tilingData.gnormReciprocal));
        sch.Init(var, m, v, lr, beta1, beta2, epsilon, grad, max_grad_norm, global_grad_norm, weight_decay,
                 var_out, m, v);
        sch.Process();
    }

    return;
}
