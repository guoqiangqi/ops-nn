/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */
#include "confusion_mul_grad.h"

template <uint32_t schMode>
__global__ __aicore__ void confusion_mul_grad(GM_ADDR input0, GM_ADDR input1, GM_ADDR input2,
                                              GM_ADDR output0, GM_ADDR output1,
                                              GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ConfusionMulGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(ConfusionMulGradTilingData, tilingData, tiling);

    if constexpr (schMode == CONFUSION_MUL_GRAD_SCH_MODE_DEFAULT) {
        NsConfusionMulGrad::KernelConfusionMulGrad<DTYPE_INPUT0> op;
        op.Init(input0, input1, input2, output0, output1, workspace, &tilingData);
        op.Process();
    }
}
