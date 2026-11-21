/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Dummy kernel entry: exists so ascendc_impl_build.py emits the dynamic impl.py for this op.
// ascend950 上 MatMulV2 由 matmul_to_matmul_v3_fusion_pass 重写为 MatMulV3 执行，
// 此 entry 仅用于满足 binary 编译与 tiling key 推断，运行时不会调度到该实现。
#include "kernel_tensor.h"

using namespace AscendC;

__global__ __aicore__ void mat_mul_v2(GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR biasGM, GM_ADDR offsetWGM, GM_ADDR yGM,
                                      GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    // dummy entry, do nothing
}
