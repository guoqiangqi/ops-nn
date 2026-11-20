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
#include "scatter_update_tiling_data.h"
#include "scatter_update_310b.h"

using namespace AscendC;

#define TILING_KEY_310B_FP16_INT32 0
#define TILING_KEY_310B_FP16_INT64 1
#define TILING_KEY_310B_FP32_INT32 2
#define TILING_KEY_310B_FP32_INT64 3
#define TILING_KEY_310B_INT32_INT32 4
#define TILING_KEY_310B_INT32_INT64 5

extern "C" __global__ __aicore__ void scatter_update(GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR varRef,
                                                     GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr) {
        return;
    }
    SetSysWorkspace(workspace);

    REGISTER_TILING_DEFAULT(ScatterUpdateTilingData310B);
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    if (TILING_KEY_IS(TILING_KEY_310B_FP16_INT32)) {
        ScatterUpdate310B<half, int32_t> op(tilingData);
        op.Init(var, indices, updates, varRef);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_310B_FP16_INT64)) {
        ScatterUpdate310B<half, int64_t> op(tilingData);
        op.Init(var, indices, updates, varRef);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_310B_FP32_INT32)) {
        ScatterUpdate310B<float, int32_t> op(tilingData);
        op.Init(var, indices, updates, varRef);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_310B_FP32_INT64)) {
        ScatterUpdate310B<float, int64_t> op(tilingData);
        op.Init(var, indices, updates, varRef);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_310B_INT32_INT32)) {
        ScatterUpdate310B<int32_t, int32_t> op(tilingData);
        op.Init(var, indices, updates, varRef);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_310B_INT32_INT64)) {
        ScatterUpdate310B<int32_t, int64_t> op(tilingData);
        op.Init(var, indices, updates, varRef);
        op.Process();
    }
}
