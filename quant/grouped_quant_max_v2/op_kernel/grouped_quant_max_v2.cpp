/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "arch35/grouped_quant_max_v2_dynamic_kernel.h"
#include "arch35/grouped_quant_max_v2_static_kernel.h"
#include "arch35/grouped_quant_max_v2_tiling_data.h"
#include "arch35/grouped_quant_max_v2_struct.h"

#define FLOAT_OVERFLOW_MODE_CTRL 60

using namespace AscendC;
using namespace NsGroupedQuantMaxV2;

template <uint64_t RoundMode, uint64_t QuantMode>
__global__ __aicore__ void grouped_quant_max_v2(GM_ADDR x, GM_ADDR scale, GM_ADDR groupList, GM_ADDR y, GM_ADDR amax,
                                                GM_ADDR yScale, GM_ADDR workspace, GM_ADDR tiling)
{
    int64_t oriOverflowMode = GetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>();
    REGISTER_TILING_DEFAULT(GroupedQuantMaxV2TilingData);
    GET_TILING_DATA_WITH_STRUCT(GroupedQuantMaxV2TilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    GM_ADDR usrWorkspace = GetUserWorkspace(workspace);
    if constexpr (QuantMode == TPL_QUANT_MODE_DYNAMIC) {
        RunDynamicKernel<DTYPE_X, DTYPE_Y, RoundMode>(&tilingData, x, scale, groupList, y, amax, yScale, usrWorkspace);
    } else {
        static_assert(QuantMode == TPL_QUANT_MODE_STATIC, "Unsupported quantization mode");
        RunStaticKernel<DTYPE_X, DTYPE_Y, RoundMode>(&tilingData, x, scale, groupList, y, amax, yScale, usrWorkspace);
    }
    SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(oriOverflowMode);
}
