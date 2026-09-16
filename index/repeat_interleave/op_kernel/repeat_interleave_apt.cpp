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
 * \file repeat_interleave.cpp
 * \brief
 */

#include "arch35/repeat_interleave.h"
#include "arch35/repeat_interleave_small.h"
#include "arch35/repeat_interleave_scalar.h"
#include "arch35/repeat_interleave_simt.h"

using namespace RepeatInterleave;

#define BATCH_TILING_REPEAT_SCALAR 101
#define BATCH_TILING_REPEAT_TENSOR 102
#define BATCH_TILING_SPLIT_REPEATS_SHAPE_INT32 201
#define BATCH_TILING_SPLIT_REPEATS_SHAPE_INT64 202
#define BATCH_TILING_SIMT_NON_CONTIGUOUS_INT32 301
#define BATCH_TILING_SIMT_NON_CONTIGUOUS_INT64 302

extern "C" __global__ __aicore__ void repeat_interleave(GM_ADDR x, GM_ADDR repeats, GM_ADDR y, GM_ADDR workspace,
                                                        GM_ADDR tiling)
{
    if (workspace == nullptr) {
        return;
    }
    SetSysWorkspace(workspace);
    GM_ADDR userWs = GetUserWorkspace(workspace);
    if (userWs == nullptr) {
        return;
    }
    TPipe pipe;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    if (TILING_KEY_IS(BATCH_TILING_SPLIT_REPEATS_SHAPE_INT32)) {
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveTilingKernelDataSmall, tilingData, tiling);
        const RepeatInterleaveTilingKernelDataSmall& tilingInfo = tilingData;
        RepeatInterleaveSmall<DTYPE_X, DTYPE_REPEATS, int32_t> op(pipe, tilingInfo);
        op.Init(x, repeats, y, userWs);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_TILING_SPLIT_REPEATS_SHAPE_INT64)) {
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveTilingKernelDataSmall, tilingData, tiling);
        const RepeatInterleaveTilingKernelDataSmall& tilingInfo = tilingData;
        RepeatInterleaveSmall<DTYPE_X, DTYPE_REPEATS, int64_t> op(pipe, tilingInfo);
        op.Init(x, repeats, y, userWs);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_TILING_REPEAT_SCALAR)) {
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveTilingKernelDataNorm, tilingData, tiling);
        const RepeatInterleaveTilingKernelDataNorm& tilingInfo = tilingData;
        RepeatInterleave::RepeatInterleaveScalarImpl<DTYPE_X, DTYPE_REPEATS> op(tilingInfo, pipe);
        op.Init(x, repeats, y, userWs);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_TILING_REPEAT_TENSOR)) {
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveTilingKernelDataNorm, tilingData, tiling);
        const RepeatInterleaveTilingKernelDataNorm& tilingInfo = tilingData;
        RepeatInterleave::RepeatInterleaveImpl<DTYPE_X, DTYPE_REPEATS> op(tilingInfo, pipe);
        op.Init(x, repeats, y, userWs);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_TILING_SIMT_NON_CONTIGUOUS_INT32)) {
        // 非连续视图输入: SIMT 逐元素映射(SIMT 参考实现统一使用 AIV_ONLY 任务类型);
        // 输出元素总数/x 视图跨度 ≤ INT32_MAX, 主拷贝 32 位索引
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveTilingKernelDataSimt, tilingData, tiling);
        const RepeatInterleaveTilingKernelDataSimt& tilingInfo = tilingData;
        RepeatInterleave::RepeatInterleaveSimtImpl<DTYPE_X, DTYPE_REPEATS, int32_t> op(pipe, tilingInfo);
        op.Init(x, repeats, y, userWs);
        op.Process();
    } else if (TILING_KEY_IS(BATCH_TILING_SIMT_NON_CONTIGUOUS_INT64)) {
        // 同上, 主拷贝 64 位索引(大形状)
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveTilingKernelDataSimt, tilingData, tiling);
        const RepeatInterleaveTilingKernelDataSimt& tilingInfo = tilingData;
        RepeatInterleave::RepeatInterleaveSimtImpl<DTYPE_X, DTYPE_REPEATS, int64_t> op(pipe, tilingInfo);
        op.Init(x, repeats, y, userWs);
        op.Process();
    }
    return;
}
