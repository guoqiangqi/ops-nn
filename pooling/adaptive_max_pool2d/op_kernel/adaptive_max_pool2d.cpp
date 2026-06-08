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
 * \file adaptive_max_pool2d.cpp
 * \brief AdaptiveMaxPool2d merged kernel entry (SIMT + RegBase via template programming)
 *
 * Template parameters (matching adaptive_max_pool2d_tiling_key.h):
 *   - TEMPLATE_MODE: 0=SIMT, 1=RegBase
 */

#include <cstdint>
#include <type_traits>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch35/adaptive_max_pool2d_tiling_key.h"
#include "arch35/adaptive_max_pool2d_tiling_data_simt.h"
#include "arch35/adaptive_max_pool2d_tiling_data_regbase.h"
#include "arch35/adaptive_max_pool2d_simt.h"
#include "arch35/adaptive_max_pool2d_regbase.h"
#include "arch35/adaptive_max_pool2d_compute_regbase.h"

using namespace AscendC;
using namespace NsAdaptiveMaxPool2d;

REGISTER_TILING_DEFAULT(AdaptiveMaxPool2dTilingDataSimt);

template <int TEMPLATE_MODE>
__global__ __aicore__ void adaptive_max_pool2d(
    GM_ADDR x, GM_ADDR y, GM_ADDR indices, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    if constexpr (TEMPLATE_MODE == 0) {
        GET_TILING_DATA_WITH_STRUCT(AdaptiveMaxPool2dTilingDataSimt, tilingData, tiling);
        AscendC::TPipe pipeBase;
        AdaptiveMaxPool2DWithSimt::AdaptiveMaxPool2DSimt<DTYPE_X, DTYPE_INDICES, int32_t, uint32_t> op(&pipeBase, &tilingData);
        op.Init(x, y, indices);
        op.Process();
    } else if constexpr (TEMPLATE_MODE == 1) {
        REGISTER_TILING_FOR_TILINGKEY("TEMPLATE_MODE == 1", AdaptiveMaxPool2dTilingDataRegBase);
        GET_TILING_DATA_WITH_STRUCT(AdaptiveMaxPool2dTilingDataRegBase, tilingData, tiling);

        AdaptiveMaxPool2dCompute<DTYPE_X, DTYPE_INDICES> op;
        op.Init(x, y, indices, workspace, &tilingData);
        op.Process(&tilingData);
    }
}