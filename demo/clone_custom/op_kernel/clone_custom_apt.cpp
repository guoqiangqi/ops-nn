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
 * \file clone_custom.cpp
 * \brief
 */

#include "arch35/clone_custom.h"

template <uint32_t schMode>
__global__ __aicore__ void clone_custom(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(CloneCustomTilingData);
    GET_TILING_DATA_WITH_STRUCT(CloneCustomTilingData, tilingData, tiling);

    // 场景1
    if constexpr (schMode == static_cast<uint32_t>(CloneCustomTilingKey::TILING_KEY_MODE_0)) {
        NsCloneCustom::CloneCustom op; // 算子kernel实例获取
        op.Init(x, y, &tilingData);      // 算子kernel实例初始化
        op.Process();                       // 算子kernel实例执行
    }
}
