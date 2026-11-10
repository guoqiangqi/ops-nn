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

#include "kernel_operator.h"
#include "arch35/acts_ulq_kernel.h"
#include "arch35/acts_ulq_tiling_struct.h"

// elewise 一维单形态入口:
// RANK 模板分叉取消（broadcast 坐标系删除，ASCENDC_TPL 声明同步移除），
// dtype 组合仍由 binList 按 def.cpp 实例化；workspace 参数保留不读（新流水纯 UB）。
__global__ __aicore__ void acts_ulq(GM_ADDR x, GM_ADDR clamp_min, GM_ADDR clamp_max, GM_ADDR y, GM_ADDR clamp_min_mask,
                                    GM_ADDR clamp_max_mask, GM_ADDR x_clamped_loss, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_NONE_TILING;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    GET_TILING_DATA_WITH_STRUCT(ActsUlqTilingData, td, tiling);
    ActsUlqKernel<DTYPE_X, DTYPE_CLAMP_MIN_MASK> kernel;
    kernel.Init(x, clamp_min, clamp_max, y, clamp_min_mask, clamp_max_mask, x_clamped_loss, &td);
    kernel.Process();
}
