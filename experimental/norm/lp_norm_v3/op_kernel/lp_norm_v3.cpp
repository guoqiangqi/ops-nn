/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Shi Xiangyang <@shi-xiangyang225>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */


/*!
 * \file lp_norm_v3.cpp
 * \brief
 */

#include "lp_norm_v3.h"

enum class LpNormV3TilingKey : uint32_t
{
    TILING_KEY_EXAMPLE_FLOAT = 0,
    TILING_KEY_EXAMPLE_HALF = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void lp_norm_v3(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(LpNormV3TilingData);
    GET_TILING_DATA_WITH_STRUCT(LpNormV3TilingData, tilingData, tiling);

    // 场景1
    if constexpr (schMode == static_cast<uint32_t>(LpNormV3TilingKey::TILING_KEY_EXAMPLE_FLOAT)) {
        NsLpNormV3::LpNormV3<float> op; // 算子kernel实例获取
        op.Init(x, y , workspace, &tilingData);      // 算子kernel实例初始化
        op.Process();                       // 算子kernel实例执行
    }
    // 场景2
    if constexpr (schMode == static_cast<uint32_t>(LpNormV3TilingKey::TILING_KEY_EXAMPLE_HALF)) {
        NsLpNormV3::LpNormV3<half> op; 
        op.Init(x, y , workspace, &tilingData);      
        op.Process();                       
    }
}
