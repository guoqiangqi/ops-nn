/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

/*!
 * \file max_pool3d_grad_apt.cpp
 * \brief
 */

#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
#include "./arch35/max_pool3d_grad_small_kernel_gather.h"
#define SMALL_KERNEL_GATHER 1111
#endif

using namespace AscendC;

template <typename TYPE_ORIG_X, typename TYPE_ORIG_Y, typename TYPE_GRADS, typename TYPE_Y>
extern "C" __global__ __aicore__ void max_pool3d_grad(
    GM_ADDR orig_x, GM_ADDR orig_y, GM_ADDR grads, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr || GetUserWorkspace(workspace) == nullptr || g_coreType == AIC) {
        return;
    }

    TPipe pipe;
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
    if constexpr (True) {
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
        REGISTER_TILING_DEFAULT(Pool3DGradNameSpace::Pool3DGradNCDHWTilingData);
        REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 1111", Pool3DGradNameSpace::Pool3DGradNCDHWTilingData);
        GET_TILING_DATA_WITH_STRUCT(Pool3DGradNameSpace::Pool3DGradNCDHWTilingData, tilingData, tiling);
        MaxPool3DSmallKernelGatherNameSpace::Pool3DGradGatherKernel<DTYPE_ORIG_X, DTYPE_ORIG_Y, DTYPE_GRADS, DTYPE_Y> op(pipe, tilingData);
        op.Init(orig_x, orig_y, grads, y);
        op.Process();
    }
#endif
}
