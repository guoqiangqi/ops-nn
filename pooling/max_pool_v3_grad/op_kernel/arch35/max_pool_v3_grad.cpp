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
 * \file max_pool_v3_grad.cpp
 * \brief Kernel entry for MaxPoolV3Grad.
 */

#include "max_pool_v3_grad_simt.h"

template <uint32_t schMode>
__global__ __aicore__ void max_pool_v3_grad(
    GM_ADDR orig_input,
    GM_ADDR orig_output,
    GM_ADDR grad,
    GM_ADDR out_grad,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MaxPoolV3GradTilingData);
    GET_TILING_DATA_WITH_STRUCT(
        MaxPoolV3GradTilingData,
        tilingData,
        tiling);

    if constexpr (
        schMode ==
        MAX_POOL_V3_GRAD_TPL_MODE_NCHW) {
        NsMaxPoolV3Grad::Process<
            DTYPE_ORIG_INPUT,
            false>(
                orig_input,
                orig_output,
                grad,
                out_grad,
                workspace,
                &tilingData);
    } else {
        NsMaxPoolV3Grad::Process<
            DTYPE_ORIG_INPUT,
            true>(
                orig_input,
                orig_output,
                grad,
                out_grad,
                workspace,
                &tilingData);
    }
}
