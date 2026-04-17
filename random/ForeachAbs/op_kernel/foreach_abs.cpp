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
 * \file foreach_abs.cpp
 * \brief kernel entry for ForeachAbs operator
 */

#include "arch35/foreach_abs_simt.h"

enum class ForeachAbsTilingKey : uint32_t {
    TILING_KEY_FP32 = 0,
    TILING_KEY_FP16 = 1,
    TILING_KEY_INT32 = 2,
};

template <uint32_t schMode>
__global__ __aicore__ void foreach_abs(GM_ADDR inputs, GM_ADDR outputs, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ForeachAbsTilingData);
    GET_TILING_DATA_WITH_STRUCT(ForeachAbsTilingData, tilingData, tiling);
    
    if constexpr (schMode == static_cast<uint32_t>(ForeachAbsTilingKey::TILING_KEY_FP32)) {
        NsForeachAbs::ProcessTensorList<float>(inputs, outputs, &tilingData);
    }
    
    if constexpr (schMode == static_cast<uint32_t>(ForeachAbsTilingKey::TILING_KEY_FP16)) {
        NsForeachAbs::ProcessTensorList<half>(inputs, outputs, &tilingData);
    }
    
    if constexpr (schMode == static_cast<uint32_t>(ForeachAbsTilingKey::TILING_KEY_INT32)) {
        NsForeachAbs::ProcessTensorList<int32_t>(inputs, outputs, &tilingData);
    }
}