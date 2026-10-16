/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "mlp_chunk_sum_exp.h"
#include "kernel_operator.h"

extern "C" __global__ __aicore__ void mlp_chunk_sum_exp(GM_ADDR logits, GM_ADDR global_max, GM_ADDR local_sum_exp,
                                                        GM_ADDR logits_submax, GM_ADDR exp_logits, GM_ADDR workspace,
                                                        GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    AscendC::TPipe pipe;

    if (TILING_KEY_IS(0)) {
        LocalSumExpCompute<bfloat16_t> op;
        op.Init(logits, global_max, local_sum_exp, logits_submax, exp_logits, workspace, tiling_data, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(1)) {
        LocalSumExpCompute<float> op;
        op.Init(logits, global_max, local_sum_exp, logits_submax, exp_logits, workspace, tiling_data, &pipe);
        op.Process();
    }
}
