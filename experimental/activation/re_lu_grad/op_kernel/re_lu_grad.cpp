/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Shi Xiangyang <@shi-xiangyang225>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file re_lu_grad.cpp
 * \brief ReLUGrad算子的kernel入口函数
 */

#include "re_lu_grad.h"

enum class ReLUGradTilingKey : uint32_t
{
    TILING_KEY_FLOAT = 0,
    TILING_KEY_FLOAT16 = 1,
    TILING_KEY_BF16 = 2,
};

template <uint32_t schMode>
__global__ __aicore__ void re_lu_grad(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                       GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ReLUGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(ReLUGradTilingData, tilingData, tiling);

    if constexpr (schMode == static_cast<uint32_t>(ReLUGradTilingKey::TILING_KEY_FLOAT)) {
        NsReLUGrad::ReLUGrad<float> op;
        op.Init(x, y, z, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(ReLUGradTilingKey::TILING_KEY_FLOAT16)) {
        NsReLUGrad::ReLUGrad<half> op;
        op.Init(x, y, z, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(ReLUGradTilingKey::TILING_KEY_BF16)) {
        NsReLUGrad::ReLUGrad<bfloat16_t> op;
        op.Init(x, y, z, &tilingData);
        op.Process();
    }
}
