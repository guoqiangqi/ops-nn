/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "arch35/swiglu_group_grad_simt.h"

template <uint64_t hasClamp, uint64_t isWeight, uint64_t isGroupIndex>
__global__ __aicore__ void swiglu_group_grad(
    GM_ADDR gradY, GM_ADDR x, GM_ADDR weight, GM_ADDR yOrigin, GM_ADDR groupIndex,
    GM_ADDR gradX, GM_ADDR gradWeight,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SwigluGroupGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(SwigluGroupGradTilingData, tilingData, tiling);

    if (tilingData.totalRows == 0) { return; }

    NsSwigluGroupGrad::Process<DTYPE_GRAD_Y,
        static_cast<bool>(hasClamp),
        static_cast<bool>(isWeight),
        static_cast<bool>(isGroupIndex)>(
        gradY, x, weight, yOrigin, groupIndex,
        gradX, gradWeight,
        &tilingData);
}
