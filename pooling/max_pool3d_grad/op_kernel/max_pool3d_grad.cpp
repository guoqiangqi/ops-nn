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
 * \file max_pool3d_with_argmax_v2.cpp
 * \brief
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "./arch35/max_pool3d_grad_big_kernel.h"
#define MAX_POOL3D_GRAD_BIG_KERNEL_FORMAT_NCDHW 611110

constexpr uint32_t PAD_DISABLE = 0;
constexpr uint32_t PAD_ENABLE = 1;
constexpr int64_t NCDHW = 0;
constexpr int64_t NDHWC = 1;

using namespace AscendC;

extern "C" __global__ __aicore__ void max_pool3d_with_argmax_v2(
    GM_ADDR x, GM_ADDR y, GM_ADDR indices, GM_ADDR workspace, GM_ADDR tiling)
{
    using mask_type = uint8_t;
#else
    using mask_type = uint16_t;
#endif
    TPipe pipe;

    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(MaxPool3DGradTiling::MaxPool3DGradNCDHWBigKernelTilingData);
    if (TILING_KEY_IS(BIG_KERNEL_FORMAT_NCHW)) {
        REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 611110", MaxPool3DGradTiling::MaxPool3DGradNCDHWBigKernelTilingData);
        GET_TILING_DATA_WITH_STRUCT(MaxPool3DGradTiling::MaxPool3DGradNCDHWBigKernelTilingData, tilingDataIn, tiling);
        const MaxPool3DGradTiling::MaxPool3DGradNCDHWBigKernelTilingData* __restrict tilingData = &tilingDataIn;
        MaxPool3DGradBigKernel::MaxPool3DGradNCDHWBigKernel<DTYPE_X, float, DTYPE_ARGMAX> op(&pipe,                                                                                            tilingData);
        op.Init(x, y, indices);
        op.Process();
    }
}