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
 * \file mlp_gather_backward.cpp
 * \brief MlpGatherBackward kernel 入口：tilingKey 0/1/2 分发 bf16/fp16/fp32 模板分支
 */
#include "kernel_operator.h"
#include "gather_backward_stable.h"

extern "C" __global__ __aicore__ void mlp_gather_backward(GM_ADDR grady, GM_ADDR idx, GM_ADDR gradx, GM_ADDR workspace,
                                                          GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    using namespace GatherBackward;

    SetSysWorkspace(workspace);
    __gm__ uint8_t* user = GetUserWorkspace(workspace);
    TPipe pipe;
    if (TILING_KEY_IS(0)) {
        using inType = bfloat16_t;
        GatherBwdStable<inType, int32_t> gatherBwd(tiling_data, &pipe);
        gatherBwd.DoGatherBwd(grady, idx, gradx, user);
    } else if (TILING_KEY_IS(1)) {
        using inType = half;
        GatherBwdStable<inType, int32_t> gatherBwd(tiling_data, &pipe);
        gatherBwd.DoGatherBwd(grady, idx, gradx, user);
    } else if (TILING_KEY_IS(2)) {
        using inType = float;
        GatherBwdStable<inType, int32_t> gatherBwd(tiling_data, &pipe);
        gatherBwd.DoGatherBwd(grady, idx, gradx, user);
    }
}
