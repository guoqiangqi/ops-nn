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
 * \file binary_cross_entropy_backward_custom.cpp
 * \brief
 */

#include "arch35/binary_cross_entropy_backward_custom.h"

template <uint32_t schMode>
__global__ __aicore__ void binary_cross_entropy_backward_custom(GM_ADDR grad_output, GM_ADDR self, GM_ADDR target, GM_ADDR weight, GM_ADDR grad_input, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(BinaryCrossEntropyBackwardCustomTilingData);
    GET_TILING_DATA_WITH_STRUCT(BinaryCrossEntropyBackwardCustomTilingData, tilingData, tiling);

    // 场景1
    if constexpr (schMode == static_cast<uint32_t>(ELEMENTWISE_TPL_SCH_MODE_0)) {
        NsBinaryCrossEntropyBackwardCustom::BinaryCrossEntropyBackwardCustom op;
        op.Init(grad_output, self, target, weight, grad_input, workspace, &tilingData);
        op.Process();
    }
}
