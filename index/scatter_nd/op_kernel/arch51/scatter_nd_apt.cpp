/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file scatter_nd_apt.cpp
 * \brief 5162 (arch51) ScatterNd kernel entry: ND-DMA path only (see scatter_nd_dma.h for the
 *        documented duplicate-index last-wins deviation). Host tiling (IsSimdDmaTiling 5162
 *        branch) guarantees isScatterDataCopy for 5162 and rejects unsupported configs, so no
 *        simt/deterministic branches exist here.
 *        Emitted keys: 101-103 (idx32+off32), 121-123 (idx32+off64), 221-223 (idx64+off64),
 *        999 (empty tensor). Keys 201-203 (idx64+off32) are simt-only and never emitted on the
 *        DMA path (GetTilingKey pairs int64 indices with int64 offsets when isScatterDataCopy).
 */

#include "../arch35/scatter_nd_empty.h"
#include "scatter_nd_dma.h"

using namespace ScatterNdEmpty;
using namespace ScatterNdDma51;

namespace {
#define INT_INT_INT32_TILING_KEY 101
#define INT_HALF_INT32_TILING_KEY 102
#define INT_FLOAT_INT32_TILING_KEY 103

#define INT_INT_INT64_TILING_KEY 121
#define INT_HALF_INT64_TILING_KEY 122
#define INT_FLOAT_INT64_TILING_KEY 123

#define INT64_INT_INT64_TILING_KEY 221
#define INT64_HALF_INT64_TILING_KEY 222
#define INT64_FLOAT_INT64_TILING_KEY 223

#define EMPTY_TENSOR_TILING_KEY 999
} // namespace

extern "C" __global__ __aicore__ void scatter_nd(GM_ADDR indices, GM_ADDR x, GM_ADDR shape, GM_ADDR y,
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
    GET_TILING_DATA(tilingData, tiling);

    TPipe pipe;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);

    if (TILING_KEY_IS(INT_INT_INT32_TILING_KEY)) {
        ScatterNdDma<int32_t, int32_t, int32_t> op;
        op.Init(indices, x, shape, y, &tilingData, &pipe);
        op.Process(&tilingData);
    } else if (TILING_KEY_IS(INT_HALF_INT32_TILING_KEY)) {
        ScatterNdDma<int32_t, half, int32_t> op;
        op.Init(indices, x, shape, y, &tilingData, &pipe);
        op.Process(&tilingData);
    } else if (TILING_KEY_IS(INT_FLOAT_INT32_TILING_KEY)) {
        ScatterNdDma<int32_t, float, int32_t> op;
        op.Init(indices, x, shape, y, &tilingData, &pipe);
        op.Process(&tilingData);
    } else if (TILING_KEY_IS(INT_INT_INT64_TILING_KEY)) {
        ScatterNdDma<int32_t, int32_t, int64_t> op;
        op.Init(indices, x, shape, y, &tilingData, &pipe);
        op.Process(&tilingData);
    } else if (TILING_KEY_IS(INT_HALF_INT64_TILING_KEY)) {
        ScatterNdDma<int32_t, half, int64_t> op;
        op.Init(indices, x, shape, y, &tilingData, &pipe);
        op.Process(&tilingData);
    } else if (TILING_KEY_IS(INT_FLOAT_INT64_TILING_KEY)) {
        ScatterNdDma<int32_t, float, int64_t> op;
        op.Init(indices, x, shape, y, &tilingData, &pipe);
        op.Process(&tilingData);
    } else if (TILING_KEY_IS(INT64_INT_INT64_TILING_KEY)) {
        ScatterNdDma<int64_t, int32_t, int64_t> op;
        op.Init(indices, x, shape, y, &tilingData, &pipe);
        op.Process(&tilingData);
    } else if (TILING_KEY_IS(INT64_HALF_INT64_TILING_KEY)) {
        ScatterNdDma<int64_t, half, int64_t> op;
        op.Init(indices, x, shape, y, &tilingData, &pipe);
        op.Process(&tilingData);
    } else if (TILING_KEY_IS(INT64_FLOAT_INT64_TILING_KEY)) {
        ScatterNdDma<int64_t, float, int64_t> op;
        op.Init(indices, x, shape, y, &tilingData, &pipe);
        op.Process(&tilingData);
    } else if (TILING_KEY_IS(EMPTY_TENSOR_TILING_KEY)) {
        ScatterNdEmptyImpl<DTYPE_X> op(tilingData);
        op.Init(y);
    }
}
