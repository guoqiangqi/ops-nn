/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_unpool2_d.cpp
 * \brief
 */

#include "../scatter_elements_v2/scatter_elements_deterministic.h"

using namespace ScatterElements;

#define MAX_UNPOOL_UINT32_IDX32_REDU_NONE_B8 1000001
#define MAX_UNPOOL_UINT32_IDX32_REDU_NONE_B16 1000002
#define MAX_UNPOOL_UINT32_IDX32_REDU_NONE_B32 1000004
#define MAX_UNPOOL_UINT32_IDX32_REDU_NONE_B64 1000008

#define MAX_UNPOOL_UINT32_IDX64_REDU_NONE_B8 1001001
#define MAX_UNPOOL_UINT32_IDX64_REDU_NONE_B16 1001002
#define MAX_UNPOOL_UINT32_IDX64_REDU_NONE_B32 1001004
#define MAX_UNPOOL_UINT32_IDX64_REDU_NONE_B64 1001008

#define MAX_UNPOOL_UINT64_IDX32_REDU_NONE_B8 1010001
#define MAX_UNPOOL_UINT64_IDX32_REDU_NONE_B16 1010002
#define MAX_UNPOOL_UINT64_IDX32_REDU_NONE_B32 1010004
#define MAX_UNPOOL_UINT64_IDX32_REDU_NONE_B64 1010008

#define MAX_UNPOOL_UINT64_IDX64_REDU_NONE_B8 1011001
#define MAX_UNPOOL_UINT64_IDX64_REDU_NONE_B16 1011002
#define MAX_UNPOOL_UINT64_IDX64_REDU_NONE_B32 1011004
#define MAX_UNPOOL_UINT64_IDX64_REDU_NONE_B64 1011008

extern "C" __global__ __aicore__ void max_unpool2_d(GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR output,
                                                       GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr) {
        return;
    }
    SetSysWorkspace(workspace);
    GM_ADDR userWS = GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }
    TPipe pipe;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    GET_TILING_DATA_WITH_STRUCT(ScatterElementsV2AscTilingData, tilingData, tiling);

    #if (ORIG_DTYPE_VAR == DT_INT8 || ORIG_DTYPE_VAR == DT_UINT8 || ORIG_DTYPE_VAR == DT_BOOL) && ORIG_DTYPE_INDICES == DT_INT32
        TILING_KEY_IS(MAX_UNPOOL_UINT32_IDX32_REDU_NONE_B8);
        TILING_KEY_IS(MAX_UNPOOL_UINT64_IDX32_REDU_NONE_B8);

        #if TILING_KEY_VAR == MAX_UNPOOL_UINT32_IDX32_REDU_NONE_B8
            KernelScatterElementsDeterm<int8_t, int32_t, uint32_t, REDU_NONE, 1> op(&tilingData, &pipe);
            op.Init(var, indices, updates, output);
            op.Process();
        #elif TILING_KEY_VAR == MAX_UNPOOL_UINT64_IDX32_REDU_NONE_B8
            KernelScatterElementsDeterm<int8_t, int32_t, uint64_t, REDU_NONE, 1> op(&tilingData, &pipe);
            op.Init(var, indices, updates, output);
            op.Process();
        #endif
    #endif

    #if (ORIG_DTYPE_VAR == DT_INT8 || ORIG_DTYPE_VAR == DT_UINT8 || ORIG_DTYPE_VAR == DT_BOOL) && ORIG_DTYPE_INDICES == DT_INT64
        TILING_KEY_IS(MAX_UNPOOL_UINT32_IDX64_REDU_NONE_B8);
        TILING_KEY_IS(MAX_UNPOOL_UINT64_IDX64_REDU_NONE_B8);

        #if TILING_KEY_VAR == MAX_UNPOOL_UINT32_IDX64_REDU_NONE_B8
            KernelScatterElementsDeterm<int8_t, int64_t, uint32_t, REDU_NONE, 1> op(&tilingData, &pipe);
            op.Init(var, indices, updates, output);
            op.Process();
        #elif TILING_KEY_VAR == MAX_UNPOOL_UINT64_IDX64_REDU_NONE_B8
            KernelScatterElementsDeterm<int8_t, int64_t, uint64_t, REDU_NONE, 1> op(&tilingData, &pipe);
            op.Init(var, indices, updates, output);
            op.Process();
        #endif
    #endif

    #if (ORIG_DTYPE_VAR == DT_INT16 || ORIG_DTYPE_VAR == DT_FLOAT16 || ORIG_DTYPE_VAR == DT_BF16)  && ORIG_DTYPE_INDICES == DT_INT32
        TILING_KEY_IS(MAX_UNPOOL_UINT32_IDX32_REDU_NONE_B16);
        TILING_KEY_IS(MAX_UNPOOL_UINT64_IDX32_REDU_NONE_B16);

        #if TILING_KEY_VAR == MAX_UNPOOL_UINT32_IDX32_REDU_NONE_B16
            KernelScatterElementsDeterm<int16_t, int32_t, uint32_t, REDU_NONE, 1> op(&tilingData, &pipe);
            op.Init(var, indices, updates, output);
            op.Process();
        #elif TILING_KEY_VAR == MAX_UNPOOL_UINT64_IDX32_REDU_NONE_B16
            KernelScatterElementsDeterm<int16_t, int32_t, uint64_t, REDU_NONE, 1> op(&tilingData, &pipe);
            op.Init(var, indices, updates, output);
            op.Process();
        #endif
    #endif

    #if (ORIG_DTYPE_VAR == DT_INT16 || ORIG_DTYPE_VAR == DT_FLOAT16 || ORIG_DTYPE_VAR == DT_BF16)  && ORIG_DTYPE_INDICES == DT_INT64
        TILING_KEY_IS(MAX_UNPOOL_UINT32_IDX64_REDU_NONE_B16);
        TILING_KEY_IS(MAX_UNPOOL_UINT64_IDX64_REDU_NONE_B16);

        #if TILING_KEY_VAR == MAX_UNPOOL_UINT32_IDX64_REDU_NONE_B16
            KernelScatterElementsDeterm<int16_t, int64_t, uint32_t, REDU_NONE, 1> op(&tilingData, &pipe);
            op.Init(var, indices, updates, output);
            op.Process();
        #elif TILING_KEY_VAR == MAX_UNPOOL_UINT64_IDX64_REDU_NONE_B16
            KernelScatterElementsDeterm<int16_t, int64_t, uint64_t, REDU_NONE, 1> op(&tilingData, &pipe);
            op.Init(var, indices, updates, output);
            op.Process();
        #endif
    #endif

    #if (ORIG_DTYPE_VAR == DT_INT32 || ORIG_DTYPE_VAR == DT_FLOAT)  && ORIG_DTYPE_INDICES == DT_INT32
        TILING_KEY_IS(MAX_UNPOOL_UINT32_IDX32_REDU_NONE_B32);
        TILING_KEY_IS(MAX_UNPOOL_UINT64_IDX32_REDU_NONE_B32);

        #if TILING_KEY_VAR == MAX_UNPOOL_UINT32_IDX32_REDU_NONE_B32
            KernelScatterElementsDeterm<int32_t, int32_t, uint32_t, REDU_NONE, 1> op(&tilingData, &pipe);
            op.Init(var, indices, updates, output);
            op.Process();
        #elif TILING_KEY_VAR == MAX_UNPOOL_UINT64_IDX32_REDU_NONE_B32
            KernelScatterElementsDeterm<int32_t, int32_t, uint64_t, REDU_NONE, 1> op(&tilingData, &pipe);
            op.Init(var, indices, updates, output);
            op.Process();
        #endif
    #endif

    #if (ORIG_DTYPE_VAR == DT_INT32 || ORIG_DTYPE_VAR == DT_FLOAT)  && ORIG_DTYPE_INDICES == DT_INT64
        TILING_KEY_IS(MAX_UNPOOL_UINT32_IDX64_REDU_NONE_B32);
        TILING_KEY_IS(MAX_UNPOOL_UINT64_IDX64_REDU_NONE_B32);

        #if TILING_KEY_VAR == MAX_UNPOOL_UINT32_IDX64_REDU_NONE_B32
            KernelScatterElementsDeterm<int32_t, int64_t, uint32_t, REDU_NONE, 1> op(&tilingData, &pipe);
            op.Init(var, indices, updates, output);
            op.Process();
        #elif TILING_KEY_VAR == MAX_UNPOOL_UINT64_IDX64_REDU_NONE_B32
            KernelScatterElementsDeterm<int32_t, int64_t, uint64_t, REDU_NONE, 1> op(&tilingData, &pipe);
            op.Init(var, indices, updates, output);
            op.Process();
        #endif
    #endif

    #if (ORIG_DTYPE_VAR == DT_INT64 || ORIG_DTYPE_VAR == DT_DOUBLE) && ORIG_DTYPE_INDICES == DT_INT32
        TILING_KEY_IS(MAX_UNPOOL_UINT32_IDX32_REDU_NONE_B64);
        TILING_KEY_IS(MAX_UNPOOL_UINT64_IDX32_REDU_NONE_B64);

        #if TILING_KEY_VAR == MAX_UNPOOL_UINT32_IDX32_REDU_NONE_B64
            KernelScatterElementsDeterm<int64_t, int32_t, uint32_t, REDU_NONE, 1> op(&tilingData, &pipe);
            op.Init(var, indices, updates, output);
            op.Process();
        #elif TILING_KEY_VAR == MAX_UNPOOL_UINT64_IDX32_REDU_NONE_B64
            KernelScatterElementsDeterm<int64_t, int32_t, uint64_t, REDU_NONE, 1> op(&tilingData, &pipe);
            op.Init(var, indices, updates, output);
            op.Process();
        #endif
    #endif

    #if (ORIG_DTYPE_VAR == DT_INT64 || ORIG_DTYPE_VAR == DT_DOUBLE) && ORIG_DTYPE_INDICES == DT_INT64
        TILING_KEY_IS(MAX_UNPOOL_UINT32_IDX64_REDU_NONE_B64);
        TILING_KEY_IS(MAX_UNPOOL_UINT64_IDX64_REDU_NONE_B64);

        #if TILING_KEY_VAR == MAX_UNPOOL_UINT32_IDX64_REDU_NONE_B64
            KernelScatterElementsDeterm<int64_t, int64_t, uint32_t, REDU_NONE, 1> op(&tilingData, &pipe);
            op.Init(var, indices, updates, output);
            op.Process();
        #elif TILING_KEY_VAR == MAX_UNPOOL_UINT64_IDX64_REDU_NONE_B64
            KernelScatterElementsDeterm<int64_t, int64_t, uint64_t, REDU_NONE, 1> op(&tilingData, &pipe);
            op.Init(var, indices, updates, output);
            op.Process();
        #endif
    #endif
}