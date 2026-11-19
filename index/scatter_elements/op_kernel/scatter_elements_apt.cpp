/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define ORIG_DTYPE_SCATTER_DATA ORIG_DTYPE_DATA
#define DTYPE_SCATTER_DATA DTYPE_DATA
#include "../scatter_elements_v2/arch35/scatter_elements_v2_dispatch.h"

extern "C" __global__ __aicore__ void scatter_elements(GM_ADDR data, GM_ADDR indices, GM_ADDR updates, GM_ADDR y,
                                                       GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    ScatterElements::RunScatterElements<true>(data, indices, updates, y, workspace, tiling);
}
