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
 * \file max_pool_grad.cpp
 * \brief
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch35/max_pool_grad_struct.h"
#include "arch35/max_pool_grad_simt_kernel.h"
#include "arch35/max_pool_grad_nhwc_bigc_kernel.h"

#ifndef TPL_INT32
#define TPL_INT32 1
#define TPL_INT64 2
#endif

constexpr int64_t NCHW = 0;
constexpr int64_t NHWC = 1;

using namespace AscendC;
using namespace MaxPoolGradNHWCNameSpace;

template <
    uint64_t INDEX_DTYPE = TPL_INT32, uint64_t IS_SIMT = 0, uint64_t IS_CHANNEL_LAST = 0,
    uint64_t IS_BIGGER_THAN_INT32 = 0, uint64_t IS_BIG_KERNEL = 0>
__global__ __aicore__ void max_pool_grad(
    GM_ADDR orig_x, GM_ADDR orig_y, GM_ADDR grads, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr || GetUserWorkspace(workspace) == nullptr || g_coreType == AIC) {
        return;
    }
    TPipe pipe;

    if constexpr (IS_SIMT == 1 && INDEX_DTYPE == TPL_INT32 && IS_CHANNEL_LAST == 0) {
        REGISTER_TILING_FOR_TILINGKEY(
            "IS_SIMT == 1 && INDEX_DTYPE == TPL_INT32 && IS_CHANNEL_LAST == 0", MaxPoolGradSimtTilingData);
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradSimtTilingData, tilingData, tiling);
        MaxPoolGrad::MaxPoolGradSIMT<DTYPE_X1, int64_t, NCHW, int32_t> op(&pipe, &tilingData);
        op.Init(orig_x, orig_y, grads, y, workspace);
        op.Process();
    } else if constexpr (IS_SIMT == 1 && INDEX_DTYPE == TPL_INT64 && IS_CHANNEL_LAST == 0) {
        REGISTER_TILING_FOR_TILINGKEY(
            "IS_SIMT == 1 && INDEX_DTYPE == TPL_INT64 && IS_CHANNEL_LAST == 0", MaxPoolGradSimtTilingData);
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradSimtTilingData, tilingData, tiling);
        MaxPoolGrad::MaxPoolGradSIMT<DTYPE_X1, int64_t, NCHW, int64_t> op(&pipe, &tilingData);
        op.Init(orig_x, orig_y, grads, y, workspace);
        op.Process();
    } else if constexpr (IS_SIMT == 1 && INDEX_DTYPE == TPL_INT32 && IS_CHANNEL_LAST == 1) {
        REGISTER_TILING_FOR_TILINGKEY(
            "IS_SIMT == 1 && INDEX_DTYPE == TPL_INT32 && IS_CHANNEL_LAST == 1", MaxPoolGradSimtTilingData);
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradSimtTilingData, tilingData, tiling);
        MaxPoolGrad::MaxPoolGradSIMT<DTYPE_X1, int64_t, NHWC, int32_t> op(&pipe, &tilingData);
        op.Init(orig_x, orig_y, grads, y, workspace);
        op.Process();
    } else if constexpr (IS_SIMT == 1 && INDEX_DTYPE == TPL_INT64 && IS_CHANNEL_LAST == 1) {
        REGISTER_TILING_FOR_TILINGKEY(
            "IS_SIMT == 1 && INDEX_DTYPE == TPL_INT64 && IS_CHANNEL_LAST == 1", MaxPoolGradSimtTilingData);
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradSimtTilingData, tilingData, tiling);
        MaxPoolGrad::MaxPoolGradSIMT<DTYPE_X1, int64_t, NHWC, int64_t> op(&pipe, &tilingData);
        op.Init(orig_x, orig_y, grads, y, workspace);
        op.Process();
    } else if constexpr (
        IS_SIMT == 0 && IS_CHANNEL_LAST == 1 && IS_BIG_KERNEL == 0 && INDEX_DTYPE == TPL_INT32 &&
        IS_BIGGER_THAN_INT32 == 0) {
        REGISTER_TILING_DEFAULT(MaxPoolGradNHWCSmallKernelTilingData);
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradNHWCSmallKernelTilingData, tilingData, tiling);
        MaxPoolGradNHWCSmallKernelNameSpace::MaxPoolGradNHWCBigCKernel<DTYPE_X1, int32_t, int32_t, 0> op(
            pipe, tilingData);
        op.Init(orig_x, grads, y);
        op.Process();
    } else if constexpr (
        IS_SIMT == 0 && IS_CHANNEL_LAST == 1 && IS_BIG_KERNEL == 0 && INDEX_DTYPE == TPL_INT32 &&
        IS_BIGGER_THAN_INT32 == 1) {
        REGISTER_TILING_DEFAULT(MaxPoolGradNHWCSmallKernelTilingData);
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradNHWCSmallKernelTilingData, tilingData, tiling);
        MaxPoolGradNHWCSmallKernelNameSpace::MaxPoolGradNHWCBigCKernel<DTYPE_X1, int32_t, int32_t, 1> op(
            pipe, tilingData);
        op.Init(orig_x, grads, y);
        op.Process();
    } else if constexpr (
        IS_SIMT == 0 && IS_CHANNEL_LAST == 1 && IS_BIG_KERNEL == 0 && INDEX_DTYPE == TPL_INT64 &&
        IS_BIGGER_THAN_INT32 == 0) {
        REGISTER_TILING_DEFAULT(MaxPoolGradNHWCSmallKernelTilingData);
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradNHWCSmallKernelTilingData, tilingData, tiling);
        MaxPoolGradNHWCSmallKernelNameSpace::MaxPoolGradNHWCBigCKernel<DTYPE_X1, int64_t, int64_t, 0> op(
            pipe, tilingData);
        op.Init(orig_x, grads, y);
        op.Process();
    } else if constexpr (
        IS_SIMT == 0 && IS_CHANNEL_LAST == 1 && IS_BIG_KERNEL == 0 && INDEX_DTYPE == TPL_INT64 &&
        IS_BIGGER_THAN_INT32 == 1) {
        REGISTER_TILING_DEFAULT(MaxPoolGradNHWCSmallKernelTilingData);
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradNHWCSmallKernelTilingData, tilingData, tiling);
        MaxPoolGradNHWCSmallKernelNameSpace::MaxPoolGradNHWCBigCKernel<DTYPE_X1, int64_t, int64_t, 1> op(
            pipe, tilingData);
        op.Init(orig_x, grads, y);
        op.Process();
    }
}
