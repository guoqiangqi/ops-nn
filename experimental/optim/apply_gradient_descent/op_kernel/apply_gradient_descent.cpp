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
 * \file apply_gradient_descent.cpp
 * \brief apply_gradient_descent classic (ascend910b) kernel entry.
 *        The element type comes from DTYPE_VAR, the schedule from the templated tiling key
 *        schMode (see apply_gradient_descent_tiling_key.h).
 */

#include "kernel_operator.h"
#include "apply_gradient_descent.h"
#include "apply_gradient_descent_tiling_data.h"

using namespace AscendC;
using namespace ApplyGradientDescentClassic;

template <uint32_t schMode>
__global__ __aicore__ void apply_gradient_descent(GM_ADDR var, GM_ADDR alpha, GM_ADDR delta, GM_ADDR var_out,
                                                  GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(ApplyGradientDescentTilingData);
    GET_TILING_DATA_WITH_STRUCT(ApplyGradientDescentTilingData, tilingData, tiling);
    TPipe pipe;
    ApplyGradientDescentKernel<DTYPE_VAR, schMode> op(&pipe);
    op.Init(var, alpha, delta, var_out, tilingData);
    op.Process();
}
