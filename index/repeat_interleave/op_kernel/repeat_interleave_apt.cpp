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
#include "arch35/repeat_interleave_repeat.h"
#include "arch35/cum_sum_exclusive.h"

using namespace RepeatInterleave;

#define BATCH_TILING_REPEAT_SCALAR 101
#define BATCH_TILING_REPEAT_TENSOR 102
#define SPLIT_REPEAT_REPEAT_INT32_CAST_TRUE_SHAPE_INT64 3011
#define SPLIT_REPEAT_REPEAT_INT32_CAST_FALSE_SHAPE_INT64 3001
#define SPLIT_REPEAT_REPEAT_INT32_CAST_FALSE_SHAPE_INT32 3000
#define SPLIT_REPEAT_REPEAT_INT64_CAST_FALSE_SHAPE_INT64 3101
#define BATCH_TILING_SPLIT_REPEATS_SHAPE_INT32 201
#define BATCH_TILING_SPLIT_REPEATS_SHAPE_INT64 202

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
    } else if (TILING_KEY_IS(SPLIT_REPEAT_REPEAT_INT32_CAST_TRUE_SHAPE_INT64)) {
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveTilingKernelRepeat, tilingData, tiling);
        const RepeatInterleaveTilingKernelRepeat& tilingInfo = tilingData;
        CumSumExclusive<DTYPE_X, DTYPE_REPEATS, int64_t, RepeatInterleaveTilingKernelRepeat> op(tilingInfo, pipe);
        op.Init(x, repeats, y, userWs);
        op.Process();
        SyncAll();
        pipe.Reset();
        RepeatInterleaveRepeatImpl<DTYPE_X, int64_t, DTYPE_REPEATS, int64_t> repeatOp(tilingInfo, pipe);
        repeatOp.Init(x, repeats, y, userWs);
        repeatOp.Process();
    } else if (TILING_KEY_IS(SPLIT_REPEAT_REPEAT_INT32_CAST_FALSE_SHAPE_INT64)) {
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveTilingKernelRepeat, tilingData, tiling);
        const RepeatInterleaveTilingKernelRepeat& tilingInfo = tilingData;
        CumSumExclusive<DTYPE_X, DTYPE_REPEATS, DTYPE_REPEATS, RepeatInterleaveTilingKernelRepeat> op(tilingInfo, pipe);
        op.Init(x, repeats, y, userWs);
        op.Process();
        SyncAll();
        pipe.Reset();
        RepeatInterleaveRepeatImpl<DTYPE_X, int64_t, DTYPE_REPEATS, DTYPE_REPEATS> repeatOp(tilingInfo, pipe);
        repeatOp.Init(x, repeats, y, userWs);
        repeatOp.Process();
    } else if (TILING_KEY_IS(SPLIT_REPEAT_REPEAT_INT32_CAST_FALSE_SHAPE_INT32)) {
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveTilingKernelRepeat, tilingData, tiling);
        const RepeatInterleaveTilingKernelRepeat& tilingInfo = tilingData;
        CumSumExclusive<DTYPE_X, DTYPE_REPEATS, DTYPE_REPEATS, RepeatInterleaveTilingKernelRepeat> op(tilingInfo, pipe);
        op.Init(x, repeats, y, userWs);
        op.Process();
        SyncAll();
        pipe.Reset();
        RepeatInterleaveRepeatImpl<DTYPE_X, int32_t, DTYPE_REPEATS, DTYPE_REPEATS> repeatOp(tilingInfo, pipe);
        repeatOp.Init(x, repeats, y, userWs);
        repeatOp.Process();
    } else if (TILING_KEY_IS(SPLIT_REPEAT_REPEAT_INT64_CAST_FALSE_SHAPE_INT64)) {
        GET_TILING_DATA_WITH_STRUCT(RepeatInterleaveTilingKernelRepeat, tilingData, tiling);
        const RepeatInterleaveTilingKernelRepeat& tilingInfo = tilingData;
        CumSumExclusive<DTYPE_X, DTYPE_REPEATS, DTYPE_REPEATS, RepeatInterleaveTilingKernelRepeat> op(tilingInfo, pipe);
        op.Init(x, repeats, y, userWs);
        op.Process();
        SyncAll();
        pipe.Reset();
        RepeatInterleaveRepeatImpl<DTYPE_X, int64_t, DTYPE_REPEATS, DTYPE_REPEATS> repeatOp(tilingInfo, pipe);
        repeatOp.Init(x, repeats, y, userWs);
        repeatOp.Process();
    }
    return;
}
