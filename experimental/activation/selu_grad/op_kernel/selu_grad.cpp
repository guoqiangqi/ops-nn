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
 * \file selu_grad.cpp
 * \brief SeluGrad kernel entry. schMode selects the compute dtype.
 */

#include "selu_grad.h"

// The tiling-key template declaration (ASCENDC_TPL_*) is only needed by the real
// kernel build; the CPU-simulator UT calls selu_grad<schMode> directly and does
// not ship the template_argument.h header, so skip it there.
#if defined(ASCENDC_CPU_DEBUG)
#include <cstring>
#ifndef GET_TILING_DATA_WITH_STRUCT
#define GET_TILING_DATA_WITH_STRUCT(structType, name, tilingArg) \
    structType name;                                            \
    (void)memcpy(&(name), (tilingArg), sizeof(structType))
#endif
#else
#include "selu_grad_tiling_key.h"
#endif

template <uint32_t schMode>
__global__ __aicore__ void selu_grad(GM_ADDR gradients, GM_ADDR outputs, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SeluGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(SeluGradTilingData, tilingData, tiling);

    GM_ADDR usrWorkspace = AscendC::GetUserWorkspace(workspace);

    if constexpr (schMode == SELUGRAD_TPL_SCH_MODE_0) {
        NsSeluGrad::Run<half>(gradients, outputs, y, usrWorkspace, &tilingData);
    } else if constexpr (schMode == SELUGRAD_TPL_SCH_MODE_1) {
        NsSeluGrad::Run<float>(gradients, outputs, y, usrWorkspace, &tilingData);
    } else if constexpr (schMode == SELUGRAD_TPL_SCH_MODE_3) {
        NsSeluGrad::Run<int32_t>(gradients, outputs, y, usrWorkspace, &tilingData);
    } else if constexpr (schMode == SELUGRAD_TPL_SCH_MODE_4) {
        NsSeluGrad::Run<int8_t>(gradients, outputs, y, usrWorkspace, &tilingData);
    } else if constexpr (schMode == SELUGRAD_TPL_SCH_MODE_5) {
        NsSeluGrad::Run<uint8_t>(gradients, outputs, y, usrWorkspace, &tilingData);
    }
#if __CCE_AICORE__ != 200
    else if constexpr (schMode == SELUGRAD_TPL_SCH_MODE_2) {
        NsSeluGrad::Run<bfloat16_t>(gradients, outputs, y, usrWorkspace, &tilingData);
    }
#endif
}
