/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file index_check.cpp
 * \brief IndexCheck kernel entry point
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "index_check.h"

using namespace AscendC;
using namespace IndexCheck;

// Tiling keys for different index types
#define INDEX_CHECK_INT32 101
#define INDEX_CHECK_INT64 102

extern "C" __global__ __aicore__ void index_check(GM_ADDR x, GM_ADDR indices, 
                                                    GM_ADDR workspace, GM_ADDR tiling) {
    if (workspace == nullptr) {
        return;
    }
    SetSysWorkspace(workspace);
    GM_ADDR userWS = GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }
    
    TPipe tPipe;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    
    // x is passed for interface consistency but not used
    // Only index type matters for kernel instantiation
    if (TILING_KEY_IS(INDEX_CHECK_INT32)) {
        GET_TILING_DATA_WITH_STRUCT(optiling::IndexCheckTilingData, tilingData, tiling);
        KernelIndexCheck<int32_t> op;
        op.Init(x, indices, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(INDEX_CHECK_INT64)) {
        GET_TILING_DATA_WITH_STRUCT(optiling::IndexCheckTilingData, tilingData, tiling);
        KernelIndexCheck<int64_t> op;
        op.Init(x, indices, tilingData);
        op.Process();
    }
}
