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
 * \file add_rms_norm_mxfp8_quant_apt.cpp
 * \brief Kernel entry point with TilingKey dispatch
 */
#include "arch35/add_rms_norm_mxfp8_quant_regbase_full_load.h"
#include "arch35/add_rms_norm_mxfp8_quant_regbase_recompute.h"

using namespace AscendC;
using namespace AddRmsNormMxfp8Quant;

extern "C" __global__ __aicore__ void add_rms_norm_mxfp8_quant(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma,
    GM_ADDR y, GM_ADDR y_scale, GM_ADDR x,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;

    if (TILING_KEY_IS(1000)) {
        // Full-load + E4M3
        GET_TILING_DATA_WITH_STRUCT(AddRmsNormMxfp8QuantFullLoadTilingData, tilingData, tiling);
        KernelFullLoad<DTYPE_X1, fp8_e4m3fn_t> op(&pipe);
        op.Init(x1, x2, gamma, y, y_scale, x, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(1001)) {
        // Full-load + E5M2
        GET_TILING_DATA_WITH_STRUCT(AddRmsNormMxfp8QuantFullLoadTilingData, tilingData, tiling);
        KernelFullLoad<DTYPE_X1, fp8_e5m2_t> op(&pipe);
        op.Init(x1, x2, gamma, y, y_scale, x, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(2000)) {
        // Recompute + E4M3
        GET_TILING_DATA_WITH_STRUCT(AddRmsNormMxfp8QuantRecomputeTilingData, tilingData, tiling);
        KernelRecompute<DTYPE_X1, fp8_e4m3fn_t> op(&pipe);
        op.Init(x1, x2, gamma, y, y_scale, x, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(2001)) {
        // Recompute + E5M2
        GET_TILING_DATA_WITH_STRUCT(AddRmsNormMxfp8QuantRecomputeTilingData, tilingData, tiling);
        KernelRecompute<DTYPE_X1, fp8_e5m2_t> op(&pipe);
        op.Init(x1, x2, gamma, y, y_scale, x, &tilingData);
        op.Process();
    }
}
