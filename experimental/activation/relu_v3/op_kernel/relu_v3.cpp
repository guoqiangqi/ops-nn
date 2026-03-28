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
 * \file relu_v3.cpp
 * \brief
 */

#include "relu_v3.h"

// ICPU UT 会在同一可执行文件内按 DTYPE_X 链入多份本文件；模板形参只有 schMode 时符号会 ODR 冲突，
// 链接器只保留一份实现。通过宏为各 UT 翻译单元指定不同入口名（默认 relu_v3 与线上 binary 一致）。
#ifndef RELU_V3_KERNEL_ENTRY
#define RELU_V3_KERNEL_ENTRY relu_v3
#endif

template <uint32_t schMode>
__global__ __aicore__ void RELU_V3_KERNEL_ENTRY(GM_ADDR x, GM_ADDR y, GM_ADDR mask, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    REGISTER_TILING_DEFAULT(ReluV3TilingData);
    GET_TILING_DATA_WITH_STRUCT(ReluV3TilingData, tilingData, tiling);

    if constexpr (schMode == ELEMENTWISE_TPL_SCH_MODE_0) {
        return;
    }

    NsReluV3::ReluV3<DTYPE_X> op;
    op.Init(x, y, mask, &tilingData);
    op.Process();
}
