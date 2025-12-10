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

/*
 * 入口函数必须是一个非模板的 __global__，名字叫 log_softmax_v3，
 * 由 TBE 通过 -Dlog_softmax_v3=log_softmax_v3_0_tilingkey 之类的宏
 * 重命名为实际要编译/链接的符号。
 *
 * dtype 的分发仍然通过 tiling key 完成：
 *   1 -> fp16
 *   2 -> fp32
 *   3 -> bf16
 */
extern "C" __global__ __aicore__
void log_softmax_v3(GM_ADDR input,
                    GM_ADDR output,
                    GM_ADDR workspace,
                    GM_ADDR tiling)
{
    (void)workspace;

    // 使用 AscendC 公共 tiling 宏把 tiling buffer 解析为 LogSoftmaxV3TilingData
    REGISTER_TILING_DEFAULT(LogSoftmaxV3TilingData);
    GET_TILING_DATA_WITH_STRUCT(LogSoftmaxV3TilingData, tilingData, tiling);

    // 根据 tiling key 做 dtype 分支：
    // 这些 key 必须和 host 侧 log_softmax_v3_tiling.cpp 里 SetTilingKey 保持一致
    if (TILING_KEY_IS(1)) {              // fp16
        LogSoftmaxV3DNZFloat16 op;
        op.Init(input, output, workspace, &tilingData);
        op.Process();
    } 
    if (TILING_KEY_IS(2)) {       // fp32
        LogSoftmaxV3DNZFloat op;
        op.Init(input, output, workspace, &tilingData);
        op.Process();
    } 
    // if (TILING_KEY_IS(3)) {       // bf16
    //     LogSoftmaxV3DNZBfloat16 op;
    //     op.Init(input, output, workspace, &tilingData);
    //     op.Process();
    // }
}
