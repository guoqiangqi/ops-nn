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
 * \file log_softmax_v3.cpp
 * \brief LogSoftmaxV3 aicore kernel entry (vectorized ND version)
 */

#include "log_softmax_v3.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace LogSoftmaxV3;

extern "C" __global__ __aicore__ void log_softmax_v3(GM_ADDR input,
                                                     GM_ADDR output,
                                                     GM_ADDR workspace,
                                                     GM_ADDR tiling)
{
    (void)workspace;

    REGISTER_TILING_DEFAULT(LogSoftmaxV3TilingData);
    GET_TILING_DATA_WITH_STRUCT(LogSoftmaxV3TilingData, tilingData, tiling);

    // 注意：GetTilingKey 在 AscendC 命名空间里
    const uint32_t key = static_cast<uint32_t>(AscendC::GetTilingKey());

    if (key == static_cast<uint32_t>(LogSoftmaxV3TilingKey::TILING_KEY_FP16)) {
        LogSoftmaxV3DNZFloat16 op;
        op.Init(input, output, workspace, &tilingData);
        op.Process();
    } else if (key == static_cast<uint32_t>(LogSoftmaxV3TilingKey::TILING_KEY_FP32)) {
        LogSoftmaxV3DNZFloat op;
        op.Init(input, output, workspace, &tilingData);
        op.Process();
    } else if (key == static_cast<uint32_t>(LogSoftmaxV3TilingKey::TILING_KEY_BF16)) {
        LogSoftmaxV3DNZBfloat16 op;
        op.Init(input, output, workspace, &tilingData);
        op.Process();
    } else {
        // fallback：按 fp32 计算
        LogSoftmaxV3DNZFloat op;
        op.Init(input, output, workspace, &tilingData);
        op.Process();
    }
}
