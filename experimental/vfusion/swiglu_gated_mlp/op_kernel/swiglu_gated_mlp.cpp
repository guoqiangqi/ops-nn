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
extern "C" __global__ __aicore__ void swiglu_gated_mlp(GM_ADDR x, GM_ADDR weight, GM_ADDR bias,
                                                       GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(optiling::SwigluGatedMlpTilingData, tilingDataIn, tiling);
    const optiling::SwigluGatedMlpTilingData* __restrict__ tilingData = &tilingDataIn;
    if (TILING_KEY_IS(0)) {  // fp16
        NsSwigluGatedMlp::SwigluGatedMlpKernel<half, float> op;
        REGIST_MATMUL_OBJ(&op.pipe, GetSysWorkSpacePtr(),
                          op.mmGate, &tilingData->mmTiling, op.mmUp, &tilingData->mmTiling);
        op.Init(x, weight, bias, y, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(1)) {  // bf16
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
        NsSwigluGatedMlp::SwigluGatedMlpKernel<bfloat16_t, float> op;
        REGIST_MATMUL_OBJ(&op.pipe, GetSysWorkSpacePtr(),
                          op.mmGate, &tilingData->mmTiling, op.mmUp, &tilingData->mmTiling);
        op.Init(x, weight, bias, y, tilingData);
        op.Process();
#else
        // bf16 仅 __CCE_AICORE__==220 支持; op_def 仅注册 ascend910b/ascend910_93(均 220 架构),
        // 不会派发到非 220 架构, 此分支不可达。如需扩展非 220 架构, 须在 host tiling 侧
        // 对 bf16 做架构兼容性校验(不支持则 GRAPH_FAILED), 避免空函数体静默产出错误 y。
#endif
    } else if (TILING_KEY_IS(2)) {  // fp32
        NsSwigluGatedMlp::SwigluGatedMlpKernel<float, float> op;
        REGIST_MATMUL_OBJ(&op.pipe, GetSysWorkSpacePtr(),
                          op.mmGate, &tilingData->mmTiling, op.mmUp, &tilingData->mmTiling);
        op.Init(x, weight, bias, y, tilingData);
        op.Process();
    }
}
