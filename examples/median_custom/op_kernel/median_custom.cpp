/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file median_custom.cpp
 * \brief MedianCustom 算子 kernel 入口：按 tiling 的 dtype 运行期分发到对应类型模板
 */

#include "median_custom.h"

// 单一 schMode，dtype 走运行期分发（不同 T 的 UB 布局不同，需各自模板实例）
template <uint32_t schMode>
__global__ __aicore__ void median_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MedianCustomTilingData);
    GET_TILING_DATA_WITH_STRUCT(MedianCustomTilingData, td, tiling);
    uint32_t b=(uint32_t)td.batch, L=(uint32_t)td.redLen, m=(uint32_t)td.mid, dt=(uint32_t)td.dtype, ns=(uint32_t)td.nSeg;
    if (td.dtype == 0) { NsMedianCustom::MedianCustom<half> op; op.Run(x, y, z, workspace, b, L, m, dt, ns); }
    else if (td.dtype == 2) { NsMedianCustom::MedianCustom<int32_t> op; op.Run(x, y, z, workspace, b, L, m, dt, ns); }
    else if (td.dtype == 3) { NsMedianCustom::MedianCustom<bfloat16_t> op; op.Run(x, y, z, workspace, b, L, m, dt, ns); }
    else if (td.dtype == 4) { NsMedianCustom::MedianCustom<int64_t> op; op.Run(x, y, z, workspace, b, L, m, dt, ns); }
    else { NsMedianCustom::MedianCustom<float> op; op.Run(x, y, z, workspace, b, L, m, dt, ns); }
}
