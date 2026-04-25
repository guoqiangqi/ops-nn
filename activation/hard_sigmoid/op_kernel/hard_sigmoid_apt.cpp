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
 * \file hard_sigmoid_apt.cpp
 * \brief HardSigmoid kernel entry point
 */

#include "arch35/hard_sigmoid_simt.h"

enum class HardSigmoidTilingKey : uint32_t
{
    TILING_KEY_FLOAT = 0,
    TILING_KEY_FLOAT16 = 1,
    TILING_KEY_INT32 = 2,
    TILING_KEY_BF16 = 3,
};

template <uint32_t schMode>
__global__ __aicore__ void hard_sigmoid(
    GM_ADDR input_x, GM_ADDR output_y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(HardSigmoidTilingData);
    GET_TILING_DATA_WITH_STRUCT(HardSigmoidTilingData, tilingData, tiling);

    if constexpr (schMode == static_cast<uint32_t>(HardSigmoidTilingKey::TILING_KEY_FLOAT)) {
        NsHardSigmoid::Process<float, float>(input_x, output_y, &tilingData);
    }
    if constexpr (schMode == static_cast<uint32_t>(HardSigmoidTilingKey::TILING_KEY_FLOAT16)) {
        NsHardSigmoid::Process<half, half>(input_x, output_y, &tilingData);
    }
    if constexpr (schMode == static_cast<uint32_t>(HardSigmoidTilingKey::TILING_KEY_INT32)) {
        NsHardSigmoid::Process<int32_t, float>(input_x, output_y, &tilingData);
    }
    if constexpr (schMode == static_cast<uint32_t>(HardSigmoidTilingKey::TILING_KEY_BF16)) {
        NsHardSigmoid::Process<bfloat16_t, bfloat16_t>(input_x, output_y, &tilingData);
    }
}
