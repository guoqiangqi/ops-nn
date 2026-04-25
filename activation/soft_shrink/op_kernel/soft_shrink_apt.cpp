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
 * \file soft_shrink_apt.cpp
 * \brief soft_shrink operator kernel entry
 */

#include "arch35/soft_shrink_simt.h"

enum class SoftShrinkTilingKey : uint32_t
{
    TILING_KEY_FLOAT32 = 0,
    TILING_KEY_FLOAT16 = 1,
    TILING_KEY_BFLOAT16 = 2,
};

template <uint32_t schMode>
__global__ __aicore__ void soft_shrink(GM_ADDR input_x, GM_ADDR output_y,
                                        GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SoftShrinkTilingData);
    GET_TILING_DATA_WITH_STRUCT(SoftShrinkTilingData, tilingData, tiling);

    if constexpr (schMode == static_cast<uint32_t>(SoftShrinkTilingKey::TILING_KEY_FLOAT32)) {
        NsSoftShrink::Process<float>(input_x, output_y, &tilingData);
    }

    if constexpr (schMode == static_cast<uint32_t>(SoftShrinkTilingKey::TILING_KEY_FLOAT16)) {
        NsSoftShrink::Process<half>(input_x, output_y, &tilingData);
    }

    if constexpr (schMode == static_cast<uint32_t>(SoftShrinkTilingKey::TILING_KEY_BFLOAT16)) {
        NsSoftShrink::Process<bfloat16_t>(input_x, output_y, &tilingData);
    }
}
