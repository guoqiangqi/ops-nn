/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhou Jianhua <@LePenseur>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <type_traits>

#include "heaviside.h"

template <typename D_T_X>
__global__ __aicore__ void heaviside(GM_ADDR x, GM_ADDR values, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(HeavisideTilingData);
    GET_TILING_DATA_WITH_STRUCT(HeavisideTilingData, tilingData, tiling);

    if constexpr (std::is_same_v<D_T_X, float> || std::is_same_v<D_T_X, half>) {
        NsHeaviside::KernelHeaviside<D_T_X> op;
        op.Init(x, values, y, &tilingData);
        op.Process();
    } else if constexpr (std::is_same_v<D_T_X, bfloat16_t>) {
        NsHeaviside::KernelHeavisideUpcast<D_T_X, float> op;
        op.Init(x, values, y, &tilingData);
        op.Process();
    } else if constexpr (std::is_same_v<D_T_X, int8_t>) {
        NsHeaviside::KernelHeavisideUpcast<D_T_X, half> op;
        op.Init(x, values, y, &tilingData);
        op.Process();
    } else {
        NsHeaviside::KernelHeavisideScalar<D_T_X> op;
        op.Init(x, values, y, &tilingData);
        op.Process();
    }
}
