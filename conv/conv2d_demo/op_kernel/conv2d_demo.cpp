/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv2d_demo.cpp
 * \brief Conv2DDemo kernel entry.
 */

#include "arch35/conv2d_demo.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void Conv2dDemo(GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace; // demo kernel does not use workspace
    // task type must be declared in the entry kernel function (as conv2d_v2 does) so the
    // compile registers kernelType/taskRation in the kernel json; 950 cube kernels run as MIX.
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(Conv2DDemoTilingData);
    GET_TILING_DATA_WITH_STRUCT(Conv2DDemoTilingData, tilingData, tiling);
    Conv2dDefaultTiling(x, filter, bias, y, &tilingData);
}
