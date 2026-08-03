/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhang Taining <@Ja_Morant__>
 * - Su Tonghua <@sutonghua>
 * - Li Xing <@li-xingHIT>
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 * @file sigmoid_grad_v2.cpp
 */
#include "sigmoid_grad_v2.h"
#include "sigmoid_grad_v2_tiling_key.h"

template <uint32_t schMode>
__global__ __aicore__ void sigmoid_grad_v2(
    GM_ADDR y, GM_ADDR dy, GM_ADDR dx, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SigmoidGradV2TilingData);
    GET_TILING_DATA_WITH_STRUCT(SigmoidGradV2TilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    if constexpr (schMode == SIGMOID_GRAD_V2_TPL_FLOAT) {
        NsSigmoidGradV2::KernelSigmoidGradV2<float> op;
        op.Init(y, dy, dx, workspace, &tilingData);
        op.Process();
    } else if constexpr (schMode == SIGMOID_GRAD_V2_TPL_FLOAT16) {
        NsSigmoidGradV2::KernelSigmoidGradV2<half> op;
        op.Init(y, dy, dx, workspace, &tilingData);
        op.Process();
    } else if constexpr (schMode == SIGMOID_GRAD_V2_TPL_BF16) {
        NsSigmoidGradV2::KernelSigmoidGradV2<bfloat16_t> op;
        op.Init(y, dy, dx, workspace, &tilingData);
        op.Process();
    }
}
