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
 * \file softshrink_grad.cpp
 * \brief SoftshrinkGrad kernel entry. schMode selects the compute dtype.
 */

#include "soft_shrink_grad.h"

#if defined(ASCENDC_CPU_DEBUG)
#include <cstring>
#ifndef GET_TILING_DATA_WITH_STRUCT
#define GET_TILING_DATA_WITH_STRUCT(structType, name, tilingArg) \
    structType name;                                            \
    (void)memcpy(&(name), (tilingArg), sizeof(structType))
#endif
#else
#include "soft_shrink_grad_tiling_key.h"
#endif

template <uint32_t schMode>
__global__ __aicore__ void soft_shrink_grad(
    GM_ADDR input_grad, GM_ADDR input_x, GM_ADDR output_y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SoftshrinkGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(SoftshrinkGradTilingData, tilingData, tiling);

    GM_ADDR usrWorkspace = AscendC::GetUserWorkspace(workspace);

    if constexpr (schMode == SOFTSHRINKGRAD_TPL_SCH_MODE_0) {
        NsSoftshrinkGrad::Run<half>(input_grad, input_x, output_y, usrWorkspace, &tilingData);
    } else if constexpr (schMode == SOFTSHRINKGRAD_TPL_SCH_MODE_1) {
        NsSoftshrinkGrad::Run<float>(input_grad, input_x, output_y, usrWorkspace, &tilingData);
    }
#if __CCE_AICORE__ != 200
    else if constexpr (schMode == SOFTSHRINKGRAD_TPL_SCH_MODE_2) {
        NsSoftshrinkGrad::Run<bfloat16_t>(input_grad, input_x, output_y, usrWorkspace, &tilingData);
    }
#endif
}
