/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mish.cpp
 * \brief
 */

#include "mish.h"

enum class MishTilingKey : uint32_t
{
    TILING_KEY_FLOAT = 0,
    TILING_KEY_FLOAT16 = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void mish(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MishTilingData);
    GET_TILING_DATA_WITH_STRUCT(MishTilingData, tilingData, tiling);
    // if constexpr (schMode == static_cast<uint32_t>(MishTilingKey::TILING_KEY_EXAMPLE_FLOAT)) {
    //     NsMish::Mish<float> op; // 算子kernel实例获取
    //     op.Init(x, y, z, &tilingData);      // 算子kernel实例初始化
    //     op.Process();                       // 算子kernel实例执行
    // }
    // if constexpr (schMode == static_cast<uint32_t>(MishTilingKey::TILING_KEY_EXAMPLE_INT32)) {
    //     NsMish::Mish<int32_t> op; // 算子kernel实例获取
    //     op.Init(x, y, z, &tilingData);        // 算子kernel实例初始化
    //     op.Process();                         // 算子kernel实例执行
    // }

    // #if defined(SUPER_PERFORMANCE) && SUPER_PERFORMANCE == 1 
    //     MyMish::::KernelMishPerformace<DTYPE_X> op;
    //     op.Init(x, y, &tilingData);
    //     op.Process();
    // #else
        MyMish::KernelMish<DTYPE_X> op;
        op.Init(x, y, &tilingData);
        op.Process();
    // #endif  
}
