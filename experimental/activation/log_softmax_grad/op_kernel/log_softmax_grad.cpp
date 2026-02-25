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
 * \file log_softmax_grad.cpp
 * \brief LogSoftmaxGrad Kernel Entry Point
 *
 * This file contains the kernel entry function that dispatches to the
 * appropriate implementation based on data type.
 */

#include "kernel_operator.h"
#include "log_softmax_grad.h"

using namespace AscendC;
using namespace NsLogSoftmaxGrad;

template <uint32_t schMode>
__global__ __aicore__ void log_softmax_grad(
    GM_ADDR grad,      // Input: upstream gradient
    GM_ADDR x,         // Input: logsoftmax output
    GM_ADDR y,         // Output: gradient w.r.t. input
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    (void)schMode;

    // Register tiling data structure
    REGISTER_TILING_DEFAULT(optiling::LogSoftmaxGradTilingData);

    // Get tiling data from host
    GET_TILING_DATA_WITH_STRUCT(optiling::LogSoftmaxGradTilingData, tilingData, tiling);

    if ASCEND_IS_AIC {
        return;
    }

    KernelLogSoftmaxGrad<DTYPE_X> op;
    op.Init(grad, x, y, &tilingData);
    op.Process();
}
