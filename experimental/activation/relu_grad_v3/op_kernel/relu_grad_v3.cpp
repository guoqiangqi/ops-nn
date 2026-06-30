/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <type_traits>

#include "relu_grad_v3.h"

template <typename D_T_X>
__global__ __aicore__ void relu_grad_v3(GM_ADDR gradients, GM_ADDR features, GM_ADDR backprops, GM_ADDR workspace,
                                        GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ReluGradV3TilingData);
    GET_TILING_DATA_WITH_STRUCT(ReluGradV3TilingData, tilingData, tiling);
    AscendC::TPipe pipe;

    if constexpr (std::is_same_v<D_T_X, float>) {
        NsReluGradV3::KernelReluGradVec<D_T_X> op; // vectorized Compare+Select
        op.Init(gradients, features, backprops, &tilingData, &pipe);
        op.Process();
    } else if constexpr (std::is_same_v<D_T_X, half>) {
        NsReluGradV3::KernelReluGradCastVec<D_T_X, float> op; // half -> fp32 Compare+Select
        op.Init(gradients, features, backprops, &tilingData, &pipe);
        op.Process();
    } else if constexpr (std::is_same_v<D_T_X, bfloat16_t>) {
        NsReluGradV3::KernelReluGradCastVec<D_T_X, float> op; // bf16 -> fp32 Compare+Select
        op.Init(gradients, features, backprops, &tilingData, &pipe);
        op.Process();
    } else if constexpr (std::is_same_v<D_T_X, int8_t> || std::is_same_v<D_T_X, uint8_t>) {
        NsReluGradV3::KernelReluGradInt8Vec<D_T_X> op; // int8/uint8 -> half -> fp32 Compare+Select, cast back
        op.Init(gradients, features, backprops, &tilingData, &pipe);
        op.Process();
    } else if constexpr (std::is_same_v<D_T_X, int32_t>) {
        NsReluGradV3::KernelReluGradInt32<D_T_X> op; // int32: mask-multiply (Compare/Select lack int32)
        op.Init(gradients, features, backprops, &tilingData, &pipe);
        op.Process();
    } else {
        NsReluGradV3::KernelReluGradScalar<D_T_X> op; // int64 / double (no fp64/8-byte vector path)
        op.Init(gradients, features, backprops, &tilingData, &pipe);
        op.Process();
    }
}
