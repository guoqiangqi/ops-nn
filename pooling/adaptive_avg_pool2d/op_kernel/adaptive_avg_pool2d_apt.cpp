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
 * \file adaptive_avg_pool2d_apt.cpp
 * \brief
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch35/adaptive_avg_pool2d_simt.h"
#include "arch35/adaptive_pool2d_tiling_struct.h"

template <uint64_t TEMPLATE_MODE, uint64_t DYTPE_MODE, uint64_t MULTI_MODE, uint64_t FORMAT_MODE>
__global__ __aicore__ void adaptive_avg_pool2d(
    GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace AdaptivePool2DTiling;
    AscendC::TPipe pipeBase;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(AdaptivePool2DTiling::AdaptivePool2DSimtTilingData);
    if constexpr (TEMPLATE_MODE == TPL_MODE_2 && DYTPE_MODE == TPL_INT32_UINT32 && MULTI_MODE == TPL_MULTI_MODE_0) {
        REGISTER_TILING_FOR_TILINGKEY(
            "TEMPLATE_MODE == TPL_MODE_2 && DYTPE_MODE == TPL_INT32_UINT32 && MULTI_MODE == TPL_MULTI_MODE_0", 
            AdaptivePool2DTiling::AdaptivePool2DSimtTilingData);
        GET_TILING_DATA_WITH_STRUCT(AdaptivePool2DTiling::AdaptivePool2DSimtTilingData, tilingData, tiling);
        return;
        AdaptivePool2DWithSimt::AdaptiveAvgPool2DSimt<DTYPE_X, uint32_t, FORMAT_MODE> op(&pipeBase, &tilingData);
        AscendC::printf("wxw enter apt kernel 1");
        return;
        op.Init(x, y);
        op.Process();
    } else if constexpr (TEMPLATE_MODE == TPL_MODE_2 && DYTPE_MODE == TPL_INT64_UINT64 && MULTI_MODE == TPL_MULTI_MODE_0 ){
        REGISTER_TILING_FOR_TILINGKEY(
            "TEMPLATE_MODE == TPL_MODE_2 && DYTPE_MODE == TPL_INT64_UINT64 && MULTI_MODE == TPL_MULTI_MODE_0",
            AdaptivePool2DTiling::AdaptivePool2DSimtTilingData);
        GET_TILING_DATA_WITH_STRUCT(AdaptivePool2DTiling::AdaptivePool2DSimtTilingData, tilingData, tiling);
        AdaptivePool2DWithSimt::AdaptiveAvgPool2DSimt<DTYPE_X, uint64_t, FORMAT_MODE> op(&pipeBase, &tilingData);
        AscendC::printf("wxw enter apt kernel 2");
        return;
        op.Init(x, y);
     1   op.Process();
    }
    return;
}