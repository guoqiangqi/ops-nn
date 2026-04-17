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
 * \file foreach_add_list.cpp
 * \brief ForeachAddList operator kernel entry
 */

#include "arch35/foreach_add_list_simt.h"

enum class ForeachAddListTilingKey : uint32_t {
    TILING_KEY_FLOAT = 0,
    TILING_KEY_HALF = 1,
    TILING_KEY_INT32 = 2,
};

template <uint32_t schMode>
__global__ __aicore__ void foreach_add_list(
    GM_ADDR inputs1, GM_ADDR inputs2, GM_ADDR outputs,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ForeachAddListTilingData);
    GET_TILING_DATA_WITH_STRUCT(ForeachAddListTilingData, tilingData, tiling);
    
    if constexpr (schMode == static_cast<uint32_t>(ForeachAddListTilingKey::TILING_KEY_FLOAT)) {
        NsForeachAddList::ProcessTensorList<float>(inputs1, inputs2, outputs, &tilingData);
    } else if constexpr (schMode == static_cast<uint32_t>(ForeachAddListTilingKey::TILING_KEY_HALF)) {
        NsForeachAddList::ProcessTensorList<half>(inputs1, inputs2, outputs, &tilingData);
    } else if constexpr (schMode == static_cast<uint32_t>(ForeachAddListTilingKey::TILING_KEY_INT32)) {
        NsForeachAddList::ProcessTensorList<int32_t>(inputs1, inputs2, outputs, &tilingData);
    }
}
