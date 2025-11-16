/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
 * either express or implied, including but not limited to non-infringement, merchantability,
 * or fitness for a particular purpose.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file logsoftmax_v2.cpp
 * \brief LogSoftmaxV2 aicore kernel entry
 */

#include "logsoftmax_v2.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace LogSoftmaxV2;

extern "C" __global__ __aicore__
void logsoftmax_v2(GM_ADDR input,
                   GM_ADDR output,
                   GM_ADDR workspace,
                   GM_ADDR tiling)
{
    (void)workspace;

    // 从 tiling buffer 中解析 LogSoftmaxV2TilingData
    GET_TILING_DATA(tilingData, tiling);

#if __CCE_AICORE__ == 220
    if (TILING_KEY_IS(1)) { // fp16
        LogSoftmaxV2ND<half> op;
        op.Init(input, output, workspace,
                reinterpret_cast<const LogSoftmaxV2TilingData *>(&tilingData));
        op.Process();
    } else if (TILING_KEY_IS(2)) { // fp32
        LogSoftmaxV2ND<float> op;
        op.Init(input, output, workspace,
                reinterpret_cast<const LogSoftmaxV2TilingData *>(&tilingData));
        op.Process();
#if !(defined(__NPU_ARCH__) && __NPU_ARCH__ == 3003)
    } else if (TILING_KEY_IS(3)) { // bf16
        LogSoftmaxV2ND<bfloat16_t> op;
        op.Init(input, output, workspace,
                reinterpret_cast<const LogSoftmaxV2TilingData *>(&tilingData));
        op.Process();
#endif
    }
#else
    // 其它架构简单按 fp32 跑
    LogSoftmaxV2ND<float> op;
    op.Init(input, output, workspace,
            reinterpret_cast<const LogSoftmaxV2TilingData *>(&tilingData));
    op.Process();
#endif
}
