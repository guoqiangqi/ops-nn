/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025-2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Chen Zhanxi <@yourealize>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#include "softshrink.h"

using namespace AscendC;

template <typename D_T_X, int BUFFER_MODE>
__global__ __aicore__ void softshrink(
    GM_ADDR input_x, GM_ADDR output_y,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SoftshrinkTilingData);
    GET_TILING_DATA_WITH_STRUCT(SoftshrinkTilingData, tilingData, tiling);
    NsSoftshrink::Softshrink<D_T_X, BUFFER_MODE> op;
    op.Init(input_x, output_y, &tilingData);
    op.Process();
}
