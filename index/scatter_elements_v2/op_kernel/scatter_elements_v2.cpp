/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file scatter_elements_v2.cpp
 * \brief
 */
#if defined(__CCE_AICORE__) && __CCE_AICORE__ < 220
#include "scatter_elements_v2_310p.h"
#else
#include "scatter_elements_v2.h"
#include "scatter_elements_v2_cache_scatter.h"
#endif

template <typename VAR_T, typename IDX_T, int MODE>
__aicore__ inline void RunScatterKernel(
    const ScatterElementsV2TilingData *tilingDevice, AscendC::TPipe *pipe,
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates)
{
    KernelScatterElementsV2<VAR_T, IDX_T, MODE> op;
    op.Init(tilingDevice, pipe, var, indices, updates);
    if (tilingDevice->modeFlag == 1) {
        op.ProcessSmall();
    } else {
        op.ProcessScatter();
    }
}

extern "C" __global__ __aicore__ void scatter_elements_v2(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    const ScatterElementsV2TilingData* __restrict tilingDevice = &tiling_data;
    AscendC::TPipe pipe;
#if defined(__CCE_AICORE__) && __CCE_AICORE__ < 220
#if (defined(DTYPE_VAR))
    if (TILING_KEY_IS(0)) {
        ScatterElementsV2310PNS::scatter_elements_v2_310p_split_m<DTYPE_VAR, DTYPE_INDICES>(
            var, indices, updates, &tiling_data, &pipe);
    } else if (TILING_KEY_IS(1)) {
        ScatterElementsV2310PNS::scatter_elements_v2_310p_multy_m<DTYPE_VAR, DTYPE_INDICES>(
            var, indices, updates, &tiling_data, &pipe);
    }
#endif
#else
    if (TILING_KEY_IS(0)) {
        if constexpr (is_same<DTYPE_VAR, float>::value || is_same<DTYPE_VAR, bool>::value) {
            ScatterElementsV2NS::ScatterElementsTwoDims<DTYPE_VAR, DTYPE_INDICES> op;
            op.Init(var, indices, updates, &tiling_data, &pipe);
            op.Process();
        }
    } else if (TILING_KEY_IS(1)) {
        RunScatterKernel<DTYPE_VAR, DTYPE_INDICES, 1>(tilingDevice, &pipe, var, indices, updates);
    } else if (TILING_KEY_IS(2)) {
        RunScatterKernel<DTYPE_VAR, DTYPE_INDICES, 2>(tilingDevice, &pipe, var, indices, updates);
    } else if (TILING_KEY_IS(3)) {
        RunScatterKernel<DTYPE_VAR, DTYPE_INDICES, 3>(tilingDevice, &pipe, var, indices, updates);
    } else if (TILING_KEY_IS(4)) {
        RunScatterKernel<DTYPE_VAR, DTYPE_INDICES, 4>(tilingDevice, &pipe, var, indices, updates);
    } else if (TILING_KEY_IS(5)) {
        RunScatterKernel<DTYPE_VAR, DTYPE_INDICES, 5>(tilingDevice, &pipe, var, indices, updates);
    }
#endif
}
