/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sigmoid_grad.cpp
 * \brief SigmoidGrad kernel entry point
 */

#include "sigmoid_grad.h"
#include "tiling/tiling_api.h   "
#include "sigmoid_grad_tiling_key.h"

using namespace AscendC;

using namespace SigmoidGrad;

extern "C" __global__ __aicore__ void sigmoid_grad(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_VECTOR_CORE);

    GET_TILING_DATA(tilingData, tiling);

    GM_ADDR userWs = nullptr;

    if (TILING_KEY_IS(ELEMENTWISE_TPL_SCH_MODE_0)) {
        SigmoidGradND<float> op;
        op.Init(y, x, z, userWs, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(ELEMENTWISE_TPL_SCH_MODE_1)) {
        SigmoidGradND<half> op;
        op.Init(y, x, z, userWs, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(ELEMENTWISE_TPL_SCH_MODE_2)) {
        SigmoidGradND<bfloat16_t> op;
        op.Init(y, x, z, userWs, &tilingData);
        op.Process();
    }
}
