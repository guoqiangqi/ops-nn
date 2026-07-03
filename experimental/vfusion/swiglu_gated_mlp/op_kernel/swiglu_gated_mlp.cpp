/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "swiglu_gated_mlp_tiling_def.h"
#include "swiglu_gated_mlp_impl.hpp"
using namespace AscendC;

// DTYPE_X 由编译框架按 x 的数据类型注入(fp16->half, bf16->bfloat16_t, fp32->float),
// 各 dtype 编译为独立 kernel 二进制, 无需运行时按 TilingKey 分发。
// 未注入时给出默认值以保证可编译(如 op_kernel UT 编译, 不实际执行)。
#ifndef DTYPE_X
#define DTYPE_X half
#endif

extern "C" __global__ __aicore__ void swiglu_gated_mlp(GM_ADDR x, GM_ADDR weight, GM_ADDR bias,
                                                       GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(optiling::SwigluGatedMlpTilingData, tilingDataIn, tiling);
    const optiling::SwigluGatedMlpTilingData* __restrict__ tilingData = &tilingDataIn;
    // 数据类型由编译期 DTYPE_X 决定; cube 累加固定 fp32。
    NsSwigluGatedMlp::SwigluGatedMlpKernel<DTYPE_X, float> op;
    REGIST_MATMUL_OBJ(&op.pipe, GetSysWorkSpacePtr(),
                      op.mmGate, &tilingData->mmTiling, op.mmUp, &tilingData->mmTiling);
    op.Init(x, weight, bias, y, tilingData);
    op.Process();
}
