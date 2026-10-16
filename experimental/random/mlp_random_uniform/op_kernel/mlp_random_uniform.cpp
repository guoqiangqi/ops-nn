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
 * \file thread_random.cpp
 * \brief
 */

#include "mlp_random_uniform.h"

extern "C" __global__ __aicore__ void mlp_random_uniform(GM_ADDR self, GM_ADDR self_ref, GM_ADDR workspace,
                                                         GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    AscendC::TPipe pipe;
    GM_ADDR usrWorkspace = AscendC::GetUserWorkspace(workspace); // how is the outputGM size allocated?

    if (TILING_KEY_IS(3)) {
        MlpRandomUniform<float> op(&pipe);
        op.Init(self, self_ref, usrWorkspace, &tiling_data);
        op.Process();
    } else if (TILING_KEY_IS(1)) {
        MlpRandomUniform<half> op(&pipe);
        op.Init(self, self_ref, usrWorkspace, &tiling_data);
        op.Process();
    } else if (TILING_KEY_IS(2)) {
        MlpRandomUniform<bfloat16_t> op(&pipe);
        op.Init(self, self_ref, usrWorkspace, &tiling_data);
        op.Process();
    }
}
