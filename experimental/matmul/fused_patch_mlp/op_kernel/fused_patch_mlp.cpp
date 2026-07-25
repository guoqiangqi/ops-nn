/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "fused_patch_mlp.h"

using namespace AscendC;

// TBE kernel entry point
// Uses AIC_ONLY mode for CANN 9.1 compatibility
extern "C" __global__ __aicore__ void fused_patch_mlp(GM_ADDR x, GM_ADDR weights, GM_ADDR biases, GM_ADDR y,
                                                      GM_ADDR workspace, GM_ADDR tiling)
{
    // AIC_ONLY mode is supported on CANN 9.1
    // Note: GELU will be executed on AIC in this mode
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    GET_TILING_DATA(tilingData, tiling);

    // Dispatch based on tiling key
    if (TILING_KEY_IS(1)) {
        // FP16, generic path
        // For AIC_ONLY mode, GELU is executed on AIC using the same core
        FusedPatchMlp::KernelFusedPatchMlp<half, false> op;
        op.Init(x, weights, biases, y, workspace, &tilingData);
        op.Process();
        return;
    }

    if (TILING_KEY_IS(2)) {
        // BF16, generic path
        FusedPatchMlp::KernelFusedPatchMlp<bfloat16_t, false> op;
        op.Init(x, weights, biases, y, workspace, &tilingData);
        op.Process();
        return;
    }

    if (TILING_KEY_IS(3)) {
        // FP32, generic path
        FusedPatchMlp::KernelFusedPatchMlp<float, false> op;
        op.Init(x, weights, biases, y, workspace, &tilingData);
        op.Process();
        return;
    }

    if (TILING_KEY_IS(11)) {
        // FP16, MDL optimized path (AIC-only compatible)
        FusedPatchMlp::KernelFusedPatchMlp<half, true> op;
        op.Init(x, weights, biases, y, workspace, &tilingData);
        op.Process();
        return;
    }

    if (TILING_KEY_IS(21)) {
        // FP16, single layer (no GELU activation)
        FusedPatchMlp::KernelFusedPatchMlp<half, false> op;
        op.Init(x, weights, biases, y, workspace, &tilingData);
        op.Process();
        return;
    }

    // Tiling keys 31 and 32 require MIX mode which is not supported on CANN 9.1
    // Fallback to FP16 generic path for these keys
    if (TILING_KEY_IS(31) || TILING_KEY_IS(32)) {
        // Use FP16 generic path as fallback for unsupported MDL+pipeline modes
        FusedPatchMlp::KernelFusedPatchMlp<half, false> op;
        op.Init(x, weights, biases, y, workspace, &tilingData);
        op.Process();
        return;
    }

    // Fallback: FP16 generic path
    FusedPatchMlp::KernelFusedPatchMlp<half, false> op;
    op.Init(x, weights, biases, y, workspace, &tilingData);
    op.Process();
}
