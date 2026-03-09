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
 * \file max_pool3d_grad.cpp
 * \brief
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "max_pool3d_grad_struct.h"
#include "max_pool3d_grad_simt_kernel.h"

constexpr int64_t NCDHW = 0;
constexpr int64_t NDHWC = 1;

template <uint64_t INDEX_DTYPE = TPL_INT32, uint64_t IS_SIMT, uint64_t IS_CHANNEL_LAST = 0, uint64_t USE_INT64_INDEX>
__global__ __aicore__ void max_pool3d_grad(
    GM_ADDR orig_x, GM_ADDR orig_y, GM_ADDR grad, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::TPipe pipe;
    using namespace MaxPool3DGradOp;
    if constexpr (INDEX_DTYPE == TPL_INT32 && IS_CHANNEL_LAST == 0 && USE_INT64_INDEX == 0) {
        REGISTER_TILING_DEFAULT(MaxPool3DGradOp::MaxPool3DGradSimtTilingData);
        GET_TILING_DATA_WITH_STRUCT(MaxPool3DGradOp::MaxPool3DGradSimtTilingData, tilingData, tiling);
        MaxPool3DGrad::MaxPool3DGradSimtKernel<DTYPE_ORIG_X, int64_t, NCDHW, false, int32_t> op(&pipe, &tilingData);
        op.Init(orig_x, orig_y, grad, y, workspace);
        op.Process();
    } else if constexpr (INDEX_DTYPE == TPL_INT64 && IS_CHANNEL_LAST == 0 && USE_INT64_INDEX == 0) {
        REGISTER_TILING_DEFAULT(MaxPool3DGradOp::MaxPool3DGradSimtTilingData);
        GET_TILING_DATA_WITH_STRUCT(MaxPool3DGradOp::MaxPool3DGradSimtTilingData, tilingData, tiling);
        MaxPool3DGrad::MaxPool3DGradSimtKernel<DTYPE_ORIG_X, int64_t, NCDHW, false, int64_t> op(&pipe, &tilingData);
        op.Init(orig_x, orig_y, grad, y, workspace);
        op.Process();
    } else if constexpr (INDEX_DTYPE == TPL_INT32 && IS_CHANNEL_LAST == 1 && USE_INT64_INDEX == 0) {
        REGISTER_TILING_DEFAULT(MaxPool3DGradOp::MaxPool3DGradSimtTilingData);
        GET_TILING_DATA_WITH_STRUCT(MaxPool3DGradOp::MaxPool3DGradSimtTilingData, tilingData, tiling);
        MaxPool3DGrad::MaxPool3DGradSimtKernel<DTYPE_ORIG_X, int64_t, NDHWC, false, int32_t> op(&pipe, &tilingData);
        op.Init(orig_x, orig_y, grad, y, workspace);
        op.Process();
    } else if constexpr (INDEX_DTYPE == TPL_INT64 && IS_CHANNEL_LAST == 1 && USE_INT64_INDEX == 0) {
        REGISTER_TILING_DEFAULT(MaxPool3DGradOp::MaxPool3DGradSimtTilingData);
        GET_TILING_DATA_WITH_STRUCT(MaxPool3DGradOp::MaxPool3DGradSimtTilingData, tilingData, tiling);
        MaxPool3DGrad::MaxPool3DGradSimtKernel<DTYPE_ORIG_X, int64_t, NDHWC, false, int64_t> op(&pipe, &tilingData);
        op.Init(orig_x, orig_y, grad, y, workspace);
        op.Process();
    } else if constexpr (INDEX_DTYPE == TPL_INT32 && IS_CHANNEL_LAST == 0 && USE_INT64_INDEX == 1) {
        REGISTER_TILING_DEFAULT(MaxPool3DGradOp::MaxPool3DGradSimtTilingData);
        GET_TILING_DATA_WITH_STRUCT(MaxPool3DGradOp::MaxPool3DGradSimtTilingData, tilingData, tiling);
        MaxPool3DGrad::MaxPool3DGradSimtKernel<DTYPE_ORIG_X, int64_t, NCDHW, true, int32_t> op(&pipe, &tilingData);
        op.Init(orig_x, orig_y, grad, y, workspace);
        op.Process();
    } else if constexpr (INDEX_DTYPE == TPL_INT64 && IS_CHANNEL_LAST == 0 && USE_INT64_INDEX == 1) {
        REGISTER_TILING_DEFAULT(MaxPool3DGradOp::MaxPool3DGradSimtTilingData);
        GET_TILING_DATA_WITH_STRUCT(MaxPool3DGradOp::MaxPool3DGradSimtTilingData, tilingData, tiling);
        MaxPool3DGrad::MaxPool3DGradSimtKernel<DTYPE_ORIG_X, int64_t, NCDHW, true, int64_t> op(&pipe, &tilingData);
        op.Init(orig_x, orig_y, grad, y, workspace);
        op.Process();
    } else if constexpr (INDEX_DTYPE == TPL_INT32 && IS_CHANNEL_LAST == 1 && USE_INT64_INDEX == 1) {
        REGISTER_TILING_DEFAULT(MaxPool3DGradOp::MaxPool3DGradSimtTilingData);
        GET_TILING_DATA_WITH_STRUCT(MaxPool3DGradOp::MaxPool3DGradSimtTilingData, tilingData, tiling);
        MaxPool3DGrad::MaxPool3DGradSimtKernel<DTYPE_ORIG_X, int64_t, NDHWC, true, int32_t> op(&pipe, &tilingData);
        op.Init(orig_x, orig_y, grad, y, workspace);
        op.Process();
    } else if constexpr (INDEX_DTYPE == TPL_INT64 && IS_CHANNEL_LAST == 1 && USE_INT64_INDEX == 1) {
        REGISTER_TILING_DEFAULT(MaxPool3DGradOp::MaxPool3DGradSimtTilingData);
        GET_TILING_DATA_WITH_STRUCT(MaxPool3DGradOp::MaxPool3DGradSimtTilingData, tilingData, tiling);
        MaxPool3DGrad::MaxPool3DGradSimtKernel<DTYPE_ORIG_X, int64_t, NDHWC, true, int64_t> op(&pipe, &tilingData);
        op.Init(orig_x, orig_y, grad, y, workspace);
        op.Process();
    }
}
