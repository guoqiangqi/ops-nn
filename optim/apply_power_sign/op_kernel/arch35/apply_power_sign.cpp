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
 * \file apply_power_sign.cpp
 * \brief ApplyPowerSign kernel entry (arch35 / DAV_3510: Ascend950PR/950DT)
 */

#include "apply_power_sign.h"

template <typename D_T_X>
__global__ __aicore__ void apply_power_sign(
    GM_ADDR var,
    GM_ADDR m,
    GM_ADDR grad,
    GM_ADDR lr,
    GM_ADDR logbase,
    GM_ADDR sign_decay,
    GM_ADDR beta,
    GM_ADDR var_out,
    GM_ADDR workspace,
    GM_ADDR tiling
)
{
    REGISTER_TILING_DEFAULT(ApplyPowerSignTilingData);
    GET_TILING_DATA_WITH_STRUCT(ApplyPowerSignTilingData, tilingData, tiling);
    NsApplyPowerSign::ApplyPowerSign<D_T_X> op;
    op.Init(var, m, grad, lr, logbase, sign_decay, beta, &tilingData);
    op.Process();
}
