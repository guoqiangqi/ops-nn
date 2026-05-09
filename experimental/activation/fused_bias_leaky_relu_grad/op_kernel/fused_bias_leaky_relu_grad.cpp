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
 * \file fused_bias_leaky_relu_grad.cpp
 * \brief FusedBiasLeakyReluGrad kernel entry point
 *
 * Template parameters (matching ASCENDC_TPL_ARGS_DECL in tiling_key.h):
 *   - D_T: Data type (C_DT_FLOAT16, C_DT_FLOAT)
 *   - BUFFER_MODE: 0 = single buffer, 1 = double buffer
 *
 * Kernel selection:
 *   - sizeof(D_T) == 2 (fp16) -> FusedBiasLeakyReluGradCastFp32
 *   - sizeof(D_T) == 4 (fp32) -> FusedBiasLeakyReluGradDirect
 */

#include "fused_bias_leaky_relu_grad.h"

template <typename D_T, int BUFFER_MODE>
__global__ __aicore__ void fused_bias_leaky_relu_grad(
    GM_ADDR y_grad, GM_ADDR features, GM_ADDR x_grad,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(FusedBiasLeakyReluGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(FusedBiasLeakyReluGradTilingData, tilingData, tiling);

    if constexpr (sizeof(D_T) == 2) {
        NsFusedBiasLeakyReluGrad::FusedBiasLeakyReluGradCastFp32<D_T, BUFFER_MODE> op;
        op.Init(y_grad, features, x_grad, &tilingData);
        op.Process();
    } else {
        NsFusedBiasLeakyReluGrad::FusedBiasLeakyReluGradDirect<D_T, BUFFER_MODE> op;
        op.Init(y_grad, features, x_grad, &tilingData);
        op.Process();
    }
}
