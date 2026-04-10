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
 * \file masked_scatter.cpp
 * \brief
 */

#include "masked_scatter.h"
#include "masked_scatter_exceed.h"

extern "C" __global__ __aicore__ void masked_scatter(
    GM_ADDR x, GM_ADDR mask, GM_ADDR updates, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    if (TILING_KEY_IS(0)) {
        MaskedScatterNS::MaskedScatter op;
        op.Init(x, mask, updates, y, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(1)) {
        MaskedScatterNS::MaskedScatterExceed op;
        op.Init(x, mask, updates, y, &tilingData);
        op.Process();
    }
}
