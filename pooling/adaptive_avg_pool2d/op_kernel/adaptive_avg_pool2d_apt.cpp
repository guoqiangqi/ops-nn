/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file adaptive_avg_pool2d_apt.cpp
 * \brief
 */

#include "arch35/adaptive_avg_pool2d_simt.h"
#include "arch35/adaptive_avg_pool2d_big_kernel.h"
#include "../adaptive_pool2d_common/arch35/adaptive_avg_pool2d_struct.h"

using namespace AdaptiveAvgPool2dOp;
template <uint64_t DIV_MODE = TPL_UINT32, uint64_t IS_SIMT = 0, uint64_t IS_BIG_KERNEL = 0>
__global__ __aicore__ void adaptive_avg_pool2d(
    GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr || GetUserWorkspace(workspace) == nullptr || g_coreType == AIC) {
        return;
    }
    TPipe pipe;
    REGISTER_TILING_DEFAULT(AdaptivePool2DSimtTilingData);
    if constexpr (DIV_MODE == TPL_UINT32 && IS_SIMT == 1) {
        REGISTER_TILING_FOR_TILINGKEY("IS_SIMT == 1", AdaptivePool2DSimtTilingData);
        GET_TILING_DATA_WITH_STRUCT(AdaptivePool2DSimtTilingData, tilingData, tiling);
        AdaptiveAvgPool2dSimt<DTYPE_X, uint32_t> op(&pipe, &tilingData);
        op.Init(x, y);
        op.Process();
    } else if constexpr (DIV_MODE == TPL_UINT64 && IS_SIMT == 1) {
        REGISTER_TILING_FOR_TILINGKEY("IS_SIMT == 1", AdaptivePool2DSimtTilingData);
        GET_TILING_DATA_WITH_STRUCT(AdaptivePool2DSimtTilingData, tilingData, tiling);
        AdaptiveAvgPool2dSimt<DTYPE_X, uint64_t> op(&pipe, &tilingData);
        op.Init(x, y);
        op.Process();
    } else if constexpr (IS_BIG_KERNEL == 1) {
        REGISTER_TILING_FOR_TILINGKEY("IS_BIG_KERNEL == 1", AdaptivePool2dBigKernelTilingData);
        GET_TILING_DATA_WITH_STRUCT(AdaptivePool2dBigKernelTilingData, tilingData, tiling);
        AdaptiveAvgPool2dBigKernel<DTYPE_X> op(tilingData, pipe);
        op.Init(x, y);
        op.Process();
    }
}