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
 * \file apply_adam_w.cpp
 * \brief ApplyAdamW kernel entry point
 *
 * amsgrad and maximize are passed as runtime fields in TilingData,
 * following the apply_adagrad_d style (attrs stored in TilingData).
 * DTYPE_VAR is set by the opc toolchain from the binary.json dtype entry.
 *
 * maxGradNorm GM_ADDR may be nullptr when amsgrad=false; the kernel
 * checks tilingData->amsgrad before accessing it.
 */

#include "apply_adam_w.h"

template <uint32_t schMode>
__global__ __aicore__ void apply_adam_w(GM_ADDR var, GM_ADDR m, GM_ADDR v,
                                         GM_ADDR beta1Power, GM_ADDR beta2Power, GM_ADDR lr,
                                         GM_ADDR weightDecay, GM_ADDR beta1, GM_ADDR beta2,
                                         GM_ADDR eps, GM_ADDR grad, GM_ADDR maxGradNorm,
                                         GM_ADDR var_out, GM_ADDR m_out, GM_ADDR v_out,
                                         GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ApplyAdamWTilingData);
    GET_TILING_DATA_WITH_STRUCT(ApplyAdamWTilingData, tilingData, tiling);
    NsApplyAdamW::ApplyAdamW<DTYPE_VAR> op;
    op.Init(var, m, v, beta1Power, beta2Power, lr, weightDecay, beta1, beta2,
            eps, grad, maxGradNorm, var_out, m_out, v_out, &tilingData);
    op.Process();
}
