/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "arch35/quant_max_v2_dynamic_kernel.h"
#include "arch35/quant_max_v2_static_kernel.h"
#include "arch35/quant_max_v2_tiling_data.h"
#include "arch35/quant_max_v2_struct.h"

#define FLOAT_OVERFLOW_MODE_CTRL 60

using namespace AscendC;
using namespace NsQuantMaxV2;

// Four scene bases selected by the TilingKey: quantMode (static/dynamic) x
// hasGroup (tensor/group). amax is a mandatory output on every path.
template <uint64_t RoundMode, uint64_t QuantMode, uint64_t HasGroup>
__global__ __aicore__ void quant_max_v2(GM_ADDR x, GM_ADDR scale, GM_ADDR groupList, GM_ADDR y, GM_ADDR amax,
                                        GM_ADDR yScale, GM_ADDR workspace, GM_ADDR tiling)
{
    int64_t oriOverflowMode = GetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>();
    REGISTER_TILING_DEFAULT(QuantMaxV2DynamicTensorTilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    if constexpr (QuantMode == TPL_QUANT_MODE_DYNAMIC) {
        if constexpr (HasGroup == TPL_GROUP_MODE_GROUP) {
            REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 12 || TILING_KEY_VAR == 13 || TILING_KEY_VAR == 14",
                                          QuantMaxV2DynamicGroupTilingData);
            GET_TILING_DATA_WITH_STRUCT(QuantMaxV2DynamicGroupTilingData, tilingData, tiling);
            GM_ADDR usrWorkspace = GetUserWorkspace(workspace);
            RunDynamicGroupKernel<DTYPE_X, DTYPE_Y, RoundMode>(&tilingData, x, scale, groupList, y, amax, yScale,
                                                               usrWorkspace);
        } else {
            static_assert(HasGroup == TPL_GROUP_MODE_TENSOR, "Unsupported group mode");
            GET_TILING_DATA_WITH_STRUCT(QuantMaxV2DynamicTensorTilingData, tilingData, tiling);
            GM_ADDR usrWorkspace = GetUserWorkspace(workspace);
            RunDynamicTensorKernel<DTYPE_X, DTYPE_Y, RoundMode>(&tilingData, x, scale, groupList, y, amax, yScale,
                                                                usrWorkspace);
        }
    } else {
        static_assert(QuantMode == TPL_QUANT_MODE_STATIC, "Unsupported quantization mode");
        if constexpr (HasGroup == TPL_GROUP_MODE_GROUP) {
            REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 8 || TILING_KEY_VAR == 9 || TILING_KEY_VAR == 10",
                                          QuantMaxV2StaticGroupTilingData);
            GET_TILING_DATA_WITH_STRUCT(QuantMaxV2StaticGroupTilingData, tilingData, tiling);
            GM_ADDR usrWorkspace = GetUserWorkspace(workspace);
            RunStaticGroupKernel<DTYPE_X, DTYPE_Y, RoundMode>(&tilingData, x, scale, groupList, y, amax, yScale,
                                                              usrWorkspace);
        } else {
            static_assert(HasGroup == TPL_GROUP_MODE_TENSOR, "Unsupported group mode");
            REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 0 || TILING_KEY_VAR == 1 || TILING_KEY_VAR == 2",
                                          QuantMaxV2StaticTensorTilingData);
            GET_TILING_DATA_WITH_STRUCT(QuantMaxV2StaticTensorTilingData, tilingData, tiling);
            GM_ADDR usrWorkspace = GetUserWorkspace(workspace);
            RunStaticTensorKernel<DTYPE_X, DTYPE_Y, RoundMode>(&tilingData, x, scale, groupList, y, amax, yScale,
                                                               usrWorkspace);
        }
    }
    SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(oriOverflowMode);
}
