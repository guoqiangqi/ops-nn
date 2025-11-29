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
 * \file log_softmax_v2.cpp
 * \brief LogSoftmaxV2 aicore kernel entry (templated schMode version)
 */

#include "log_softmax_v2.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace LogSoftmaxV2;

enum class LogSoftmaxV2TilingKey : uint32_t {
    TILING_KEY_FP16 = 1,  // 对应原来的 TILING_KEY_IS(1)
    TILING_KEY_FP32 = 2,  // 对应原来的 TILING_KEY_IS(2)
    TILING_KEY_BF16 = 3,  // 对应原来的 TILING_KEY_IS(3)
};

/*
 * schMode 一般由 tiling 侧下发，用于选择不同的数据类型 / 调度模式。
 * 和 add_example 的写法保持一致，使用模板常量参数做分支。
 */
template <uint32_t schMode>
__global__ __aicore__ void log_softmax_v2(GM_ADDR input,
                                          GM_ADDR output,
                                          GM_ADDR workspace,
                                          GM_ADDR tiling)
{
    // 如果 workspace 内部实现不需要用到，可以不显式使用
    (void)workspace;

    // 注册默认的 tiling 结构体类型
    REGISTER_TILING_DEFAULT(LogSoftmaxV2TilingData);
    // 从 tiling buffer 中解析出 LogSoftmaxV2TilingData 结构
    GET_TILING_DATA_WITH_STRUCT(LogSoftmaxV2TilingData, tilingData, tiling);

    if constexpr (schMode == static_cast<uint32_t>(LogSoftmaxV2TilingKey::TILING_KEY_FP16)) {
        // fp16
        LogSoftmaxV2DNZFloat16 op;
        op.Init(input, output, workspace, &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(LogSoftmaxV2TilingKey::TILING_KEY_FP32)) {
        // fp32
        LogSoftmaxV2DNZFloat op;
        op.Init(input, output, workspace, &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(LogSoftmaxV2TilingKey::TILING_KEY_BF16)) {
        // bf16
        LogSoftmaxV2DNZBfloat16 op;
        op.Init(input, output, workspace, &tilingData);
        op.Process();
    } else {
        // 兜底：出于兼容性考虑，未知 key 走 fp32 kernel
        LogSoftmaxV2DNZFloat op;
        op.Init(input, output, workspace, &tilingData);
        op.Process();
    }
}
