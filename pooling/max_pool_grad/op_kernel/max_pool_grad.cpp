/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch35/max_pool_grad_struct.h"
#include "arch35/max_pool_grad_nchw_small_kernel.h"
#include "arch35/max_pool_grad_nchw_big_kernel.h"
#include "arch35/max_pool_grad_simt.h"
#include "arch35/max_pool_grad_nhwc_small_c_kernel.h"
#include "arch35/max_pool_grad_nhwc_big_c_kernel.h"

using namespace AscendC;
using namespace MaxPoolGradNCHWSmallKernelNameSpace;
using namespace MaxPoolGradNCHWBigKernelNameSpace;
using namespace MaxPoolGradNHWCBackwardBaseNameSpace;
using namespace MaxPoolGradNHWCSmallCKernelNameSpace;
using namespace MaxPoolGradNHWCBigCKernelNameSpace;
using MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxNCHWTilingCommonData;
using MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxNHWCTilingCommonData;
using MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxSimtTilingCommonData;

template <
    uint64_t INDEX_DTYPE = TPL_INT32,
    uint64_t IS_SIMT = 0,
    uint64_t IS_CHANNEL_LAST = 0,
    uint64_t IS_CHECK_RANGE = 0,
    uint64_t IS_BIGGER_THAN_INT32 = 0,
    uint64_t IS_BIG_KERNEL = 0>
__global__ __aicore__ void max_pool_grad(
    GM_ADDR orig_x, GM_ADDR orig_y, GM_ADDR grads, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr || GetUserWorkspace(workspace) == nullptr || g_coreType == AIC) {
        return;
    }

    TPipe pipe;
    REGISTER_TILING_DEFAULT(MaxPoolGradWithArgmaxSimtTilingCommonData);

    // NCHW Big Kernel arch35
    if constexpr (IS_BIG_KERNEL == 1 && IS_CHANNEL_LAST == 0 && IS_SIMT == 0) {
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradWithArgmaxNCHWTilingCommonData, tilingData, tiling);

        if constexpr (INDEX_DTYPE == TPL_INT32 && IS_CHECK_RANGE == 0) {
            MaxPoolGradNCHWBigKernel<DTYPE_X1, int32_t, int32_t, 0> op;
            op.Init(orig_x, orig_y, grads, y, pipe, tilingData);
            op.Process();
        } else if constexpr (INDEX_DTYPE == TPL_INT32 && IS_CHECK_RANGE == 1) {
            MaxPoolGradNCHWBigKernel<DTYPE_X1, int32_t, int32_t, 1> op;
            op.Init(orig_x, orig_y, grads, y, pipe, tilingData);
            op.Process();
        } else if constexpr (INDEX_DTYPE == TPL_INT64 && IS_CHECK_RANGE == 0) {
            MaxPoolGradNCHWBigKernel<DTYPE_X1, int64_t, int64_t, 0> op;
            op.Init(orig_x, orig_y, grads, y, pipe, tilingData);
            op.Process();
        } else if constexpr (INDEX_DTYPE == TPL_INT64 && IS_CHECK_RANGE == 1) {
            MaxPoolGradNCHWBigKernel<DTYPE_X1, int64_t, int64_t, 1> op;
            op.Init(orig_x, orig_y, grads, y, pipe, tilingData);
            op.Process();
        }
    }
    // NHWC arch35 small c kernel (IS_CHECK_RANGE => IS_PAD)
    else if constexpr (IS_SIMT == 0 && IS_CHANNEL_LAST == 1 && IS_BIG_KERNEL == 0) {
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradWithArgmaxNHWCTilingCommonData, tilingData, tiling);
        if constexpr (INDEX_DTYPE == TPL_INT32 && IS_CHECK_RANGE == 0) {
            PoolGradNHWCSmallCKernel<DTYPE_X1, int32_t, 0> op(pipe, tilingData);
            op.Init(orig_x, orig_y, grads, y);
            op.Process();
        } else if constexpr (INDEX_DTYPE == TPL_INT32 && IS_CHECK_RANGE == 1) {
            PoolGradNHWCSmallCKernel<DTYPE_X1, int32_t, 1> op(pipe, tilingData);
            op.Init(orig_x, orig_y, grads, y);
            op.Process();
        } else if constexpr (INDEX_DTYPE == TPL_INT64 && IS_CHECK_RANGE == 0) {
            PoolGradNHWCSmallCKernel<DTYPE_X1, int64_t, 0> op(pipe, tilingData);
            op.Init(orig_x, orig_y, grads, y);
            op.Process();
        } else if constexpr (INDEX_DTYPE == TPL_INT64 && IS_CHECK_RANGE == 1) {
            PoolGradNHWCSmallCKernel<DTYPE_X1, int64_t, 1> op(pipe, tilingData);
            op.Init(orig_x, orig_y, grads, y);
            op.Process();
        }
    }
    // NHWC arch35 big c kernel
    else if constexpr (IS_SIMT == 0 && IS_CHANNEL_LAST == 1 && IS_BIG_KERNEL == 1) {
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradWithArgmaxNHWCTilingCommonData, tilingData, tiling);
        if constexpr (INDEX_DTYPE == TPL_INT32 && IS_CHECK_RANGE == 0) {
            PoolGradNHWCBigCKernel<DTYPE_X1, int32_t, 0> op(pipe, tilingData);
            op.Init(orig_x, orig_y, grads, y);
            op.Process();
        } else if constexpr (INDEX_DTYPE == TPL_INT32 && IS_CHECK_RANGE == 1) {
            PoolGradNHWCBigCKernel<DTYPE_X1, int32_t, 1> op(pipe, tilingData);
            op.Init(orig_x, orig_y, grads, y);
            op.Process();
        } else if constexpr (INDEX_DTYPE == TPL_INT64 && IS_CHECK_RANGE == 0) {
            PoolGradNHWCBigCKernel<DTYPE_X1, int64_t, 0> op(pipe, tilingData);
            op.Init(orig_x, orig_y, grads, y);
            op.Process();
        } else if constexpr (INDEX_DTYPE == TPL_INT64 && IS_CHECK_RANGE == 1) {
            PoolGradNHWCBigCKernel<DTYPE_X1, int64_t, 1> op(pipe, tilingData);
            op.Init(orig_x, orig_y, grads, y);
            op.Process();
        }
    }
    // NCHW Small Kernel arch35
    else if constexpr (IS_SIMT == 0 && IS_CHANNEL_LAST == 0 && IS_BIG_KERNEL == 0) {
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradWithArgmaxNCHWTilingCommonData, tilingData, tiling);
        if constexpr (INDEX_DTYPE == TPL_INT32 && IS_CHECK_RANGE == 1) {
            PoolGradNCHWSmallKernel<DTYPE_X1, int32_t, int32_t, true> op(pipe, tilingData);
            op.Init(orig_x, orig_y, grads, y);
            op.Process();
        } else if constexpr (INDEX_DTYPE == TPL_INT64 && IS_CHECK_RANGE == 1) {
            PoolGradNCHWSmallKernel<DTYPE_X1, int64_t, int64_t, true> op(pipe, tilingData);
            op.Init(orig_x, orig_y, grads, y);
            op.Process();
        } else if constexpr (INDEX_DTYPE == TPL_INT32 && IS_CHECK_RANGE == 0) {
            PoolGradNCHWSmallKernel<DTYPE_X1, int32_t, int32_t, false> op(pipe, tilingData);
            op.Init(orig_x, orig_y, grads, y);
            op.Process();
        } else if constexpr (INDEX_DTYPE == TPL_INT64 && IS_CHECK_RANGE == 0) {
            PoolGradNCHWSmallKernel<DTYPE_X1, int64_t, int64_t, false> op(pipe, tilingData);
            op.Init(orig_x, orig_y, grads, y);
            op.Process();
        }
    }
    // SIMT NCHW branches
    else if constexpr (IS_SIMT == 1 && INDEX_DTYPE == TPL_INT32 && IS_CHANNEL_LAST == 0) {
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradWithArgmaxSimtTilingCommonData, tilingData, tiling);
        MaxPoolGrad::MaxPoolGradSIMT<DTYPE_X1, int64_t, 0, int32_t> op(&pipe, &tilingData);
        op.Init(orig_x, orig_y, grads, y, workspace);
        op.Process();
    } else if constexpr (IS_SIMT == 1 && INDEX_DTYPE == TPL_INT64 && IS_CHANNEL_LAST == 0) {
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradWithArgmaxSimtTilingCommonData, tilingData, tiling);
        MaxPoolGrad::MaxPoolGradSIMT<DTYPE_X1, int64_t, 0, int64_t> op(&pipe, &tilingData);
        op.Init(orig_x, orig_y, grads, y, workspace);
        op.Process();
    }
    // SIMT NHWC branches
    else if constexpr (IS_SIMT == 1 && INDEX_DTYPE == TPL_INT32 && IS_CHANNEL_LAST == 1) {
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradWithArgmaxSimtTilingCommonData, tilingData, tiling);
        MaxPoolGrad::MaxPoolGradSIMT<DTYPE_X1, int64_t, 1, int32_t> op(&pipe, &tilingData);
        op.Init(orig_x, orig_y, grads, y, workspace);
        op.Process();
    } else if constexpr (IS_SIMT == 1 && INDEX_DTYPE == TPL_INT64 && IS_CHANNEL_LAST == 1) {
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradWithArgmaxSimtTilingCommonData, tilingData, tiling);
        MaxPoolGrad::MaxPoolGradSIMT<DTYPE_X1, int64_t, 1, int64_t> op(&pipe, &tilingData);
        op.Init(orig_x, orig_y, grads, y, workspace);
        op.Process();
    }
}