/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file adaptive_avg_pool2d_grad.cpp
 * \brief
 */
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
#include "arch35/adaptive_avg_pool2d_grad_simt.h"
#include "arch35/adaptive_avg_pool2d_grad_nchw_big_kernel.h"
#include "arch35/adaptive_avg_pool2d_grad_struct.h"
#include "arch35/adaptive_avg_pool2d_grad_nchw_small_kernel.h"
#endif
using namespace AscendC;
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
using namespace AdaptiveAvgPool2dGradOp;
template <uint64_t TEMPLATE_MODE = TPL_SMALL_KERNEL, uint64_t INDEX_DTYPE = TPL_INT32, uint64_t IS_CHANNEL_LAST = 0>
__global__ __aicore__ void adaptive_avg_pool2d_grad(
    GM_ADDR y_grad, GM_ADDR x, GM_ADDR x_grad, GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr || GetUserWorkspace(workspace) == nullptr || g_coreType == AIC) {
        return;
    }
    TPipe pipe;
    REGISTER_TILING_DEFAULT(AdaptiveAvgPool2dGradTilingDataV35);
    if constexpr (TEMPLATE_MODE == TPL_SIMT_KERNEL) {
        GET_TILING_DATA_WITH_STRUCT(AdaptiveAvgPool2dGradTilingDataV35, tilingData, tiling);
        if constexpr (INDEX_DTYPE == TPL_INT32) {
            AdaptiveAvgPool2dGradSimt<DTYPE_X, int32_t, IS_CHANNEL_LAST> op(&pipe, &tilingData);
            op.Init(y_grad, x_grad);
            op.Process();
        } else if constexpr (INDEX_DTYPE == TPL_INT64) {
            AdaptiveAvgPool2dGradSimt<DTYPE_X, int64_t, IS_CHANNEL_LAST> op(&pipe, &tilingData);
            op.Init(y_grad, x_grad);
            op.Process();
        }
    } else if constexpr (TEMPLATE_MODE == TPL_BIG_KERNEL && IS_CHANNEL_LAST == 0) {
        GET_TILING_DATA_WITH_STRUCT(AdaptiveAvgPool2dNCHWGradBigKernelTilingDataV35, tilingData, tiling);
        if constexpr (INDEX_DTYPE == TPL_INT32) {
            AdaptiveAvgPool2dGradNCHWBigKernel<DTYPE_X, int32_t> op;
            op.Init(y_grad, x_grad, pipe, tilingData);
            op.Process();
        } else {
            AdaptiveAvgPool2dGradNCHWBigKernel<DTYPE_X, int64_t> op;
            op.Init(y_grad, x_grad, pipe, tilingData);
            op.Process();
        }
    } else if constexpr (TEMPLATE_MODE == TPL_SMALL_KERNEL && IS_CHANNEL_LAST == 0) {
        GET_TILING_DATA_WITH_STRUCT(AdaptiveAvgPool2dNCHWGradSmallKernelTilingDataV35, tilingData, tiling);
        if constexpr (INDEX_DTYPE == TPL_INT32) {
            AdaptiveAvgPool2dGradNCHWSmallKernel<DTYPE_X, int32_t> op;
            op.Init(y_grad, x_grad, pipe, tilingData);
            op.Process();
        } else {
            AdaptiveAvgPool2dGradNCHWSmallKernel<DTYPE_X, int64_t> op;
            op.Init(y_grad, x_grad, pipe, tilingData);
            op.Process();
        }
    }
}
#endif