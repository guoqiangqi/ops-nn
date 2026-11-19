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
 * \file scatter_update.cpp
 * \brief
 */

#include "scatter_update.h"

__global__ __aicore__ void scatter_update(GM_ADDR data, GM_ADDR indices, GM_ADDR updates, GM_ADDR out, GM_ADDR workspace,
                                          GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ScatterUpdateTilingData);
    GET_TILING_DATA_WITH_STRUCT(ScatterUpdateTilingData, tilingData, tiling);

    NsScatterUpdate::ScatterUpdate<DTYPE_DATA, DTYPE_INDICES> op;
    op.Init(data, indices, updates, out, &tilingData);

    // 双模式分发：模式 0 先整表拷贝再 scatter，模式 1 相反
    switch (tilingData.schMode) {
        case 1:
            op.Process(1);
            break;
        default:
            op.Process(0);
            break;
    }
}
