/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file adaptive_max_pool2d_arch35.cpp
 * \brief AdaptiveMaxPool2d kernel entry (arch35)
 *
 * Template parameters (from adaptive_max_pool2d_tiling_key.h):
 *   - D_T_X:   value data type (float / half / bfloat16_t)
 *   - D_T_IDX: index data type (int32_t / int64_t)
 */

#include "arch35/adaptive_max_pool2d.h"

template <typename D_T_X, typename D_T_IDX>
__global__ __aicore__ void adaptive_max_pool2d(
    GM_ADDR x, GM_ADDR y, GM_ADDR indices,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(AdaptiveMaxPool2dTilingData);
    GET_TILING_DATA_WITH_STRUCT(AdaptiveMaxPool2dTilingData, tilingData, tiling);
    NsAdaptiveMaxPool2d::AdaptiveMaxPool2dBase<D_T_X, D_T_IDX> op;
    op.Init(x, y, indices, workspace, &tilingData);
    op.Process();
}
