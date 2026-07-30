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
 * ApplyAdamV2 Kernel entry
 * Key encoding: dtype x adam_mode (from TilingKey)
 * RANK from TilingData, DTYPE from CANN framework (def registered Input("var") type)
 */
#include "kernel_operator.h"
#include "apply_adam_v2_kernel.h"
#include "apply_adam_v2_tiling_struct.h"

using TilingData4 = ApplyAdamV2TilingData<4>;  // RANK<=4: array dimension [4]
using TilingData8 = ApplyAdamV2TilingData<8>;  // RANK>4:  array dimension [8]

template<int RANK>
__global__ __aicore__ void apply_adam_v2(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR lr, GM_ADDR beta1,
    GM_ADDR beta2, GM_ADDR epsilon, GM_ADDR grad, GM_ADDR max_grad_norm,
    GM_ADDR global_grad_norm, GM_ADDR weight_decay, GM_ADDR step_size,
    GM_ADDR var_out, GM_ADDR m_out, GM_ADDR v_out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    GM_ADDR ins[12] = {var, m, v, lr, beta1, beta2, epsilon, grad,
                       max_grad_norm, global_grad_norm, weight_decay, step_size};
    GM_ADDR outs[3] = {var_out, m_out, v_out};

    REGISTER_NONE_TILING;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    // ALWAYS deserialize as TilingData8 (matches opParaSize=2104 from binary).
    // The tiling function also always writes TilingData8, with front-padding
    // for rank<=4 shapes. The kernel always uses RANK=8 to match.
    GET_TILING_DATA_WITH_STRUCT(TilingData8, td, tiling);
    ApplyAdamV2Kernel<DTYPE_VAR, 8> kernel;
    kernel.Init(ins, outs, &td);
    kernel.Process();
}
