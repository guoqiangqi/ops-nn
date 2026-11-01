/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sigmoid_backward_v3.cpp
 * \brief sigmoid_backward_v3 kernel
 */

#include "sigmoid_backward_v3.h"

using namespace AscendC;
using namespace SigmoidBackwardV3;

extern "C" __global__ __aicore__ void sigmoid_backward_v3(GM_ADDR in0, GM_ADDR in1, GM_ADDR out, GM_ADDR workspace,
                                                          GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);

    if (TILING_KEY_IS(0)) {
        GM_ADDR userWs = nullptr;
        SigmoidBackwardV3ND<DTYPE_X> op;
        op.Init(in0, in1, out, userWs, &tilingData);
        op.Process();
    }
}
