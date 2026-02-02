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
 * \file index_fill.cpp
 * \brief
 */
#include "index_fill_front_q.h"
#include "index_fill_front_p.h"
#include "index_fill_front_n.h"
#include "index_fill_tail_n.h"
#include "index_fill_tail_p.h"
#include "arch35/index_fill_simt.h"
#include "arch35/index_fill_simd_big_q.h"
#include "arch35/index_fill_struct.h"

#define INDEX_FILL_SIMT_TILING_KEY           10011
#define INDEX_FILL_SIMD_BIG_Q_TILING_KEY     10000
#define INDEX_FILL_SIMD_SMALL_Q_TILING_KEY   10001

using namespace IndexFillNS;

extern "C" __global__ __aicore__ void index_fill(GM_ADDR x, GM_ADDR indices, GM_ADDR value, GM_ADDR y,
                                                 GM_ADDR workspace, GM_ADDR tiling) {
    AscendC::TPipe tpipe;
#if (defined(DTYPE_X))
    if (TILING_KEY_IS(0)) {
        GET_TILING_DATA(tilingData, tiling);
        index_fill_front_q<DTYPE_X, DTYPE_INDICES>(x, indices, value, y, workspace, tiling, &tilingData, &tpipe);
    } else if (TILING_KEY_IS(1)) {
        GET_TILING_DATA(tilingData, tiling);
        index_fill_front_n<DTYPE_X, DTYPE_INDICES>(x, indices, value, y, workspace, tiling, &tilingData, &tpipe);
    } else if (TILING_KEY_IS(2)) {
        GET_TILING_DATA(tilingData, tiling);
        index_fill_front_p<DTYPE_X, DTYPE_INDICES>(x, indices, value, y, workspace, tiling, &tilingData, &tpipe);
    } else if (TILING_KEY_IS(3)) {
        GET_TILING_DATA(tilingData, tiling);
        index_fill_tail_n<DTYPE_X, DTYPE_INDICES>(x, indices, value, y, workspace, tiling, &tilingData, &tpipe);
    } else if (TILING_KEY_IS(4)) {
        GET_TILING_DATA(tilingData, tiling);
        index_fill_tail_p<DTYPE_X, DTYPE_INDICES>(x, indices, value, y, workspace, tiling, &tilingData, &tpipe);
    } else if (TILING_KEY_IS(INDEX_FILL_SIMT_TILING_KEY)) {
        KERNEL_TASK_TYPE(INDEX_FILL_SIMT_TILING_KEY, KERNEL_TYPE_AIV_ONLY);
        REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 10011", IndexFillSimtTilingData);
        GET_TILING_DATA_WITH_STRUCT(IndexFillSimtTilingData, tilingData, tiling);
        IndexFillSimt::IndexFillSimtImpl<DTYPE_X, DTYPE_INDICES, DTYPE_VALUE> op(&tilingData, &tpipe);
        op.Init(x, y, indices, value, workspace);
        op.Process();
    } else if (TILING_KEY_IS(INDEX_FILL_SIMD_BIG_Q_TILING_KEY)) {
        KERNEL_TASK_TYPE(INDEX_FILL_SIMD_BIG_Q_TILING_KEY, KERNEL_TYPE_AIV_ONLY);
        REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 10000", IndexFillSimdTilingData);
        GET_TILING_DATA_WITH_STRUCT(IndexFillSimdTilingData, tilingData, tiling);
        IndexFillSimd::IndexFillSimdImpl<DTYPE_X, DTYPE_INDICES, DTYPE_VALUE> op(&tilingData, &tpipe);
        op.Init(x, y, indices, value);
        op.Process();
    } else {
        // david芯片index_fill算子实现的保底模板.
        KERNEL_TASK_TYPE(INDEX_FILL_SIMD_SMALL_Q_TILING_KEY, KERNEL_TYPE_AIV_ONLY);
        REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 10001", IndexFillSimdTilingData);
        GET_TILING_DATA_WITH_STRUCT(IndexFillSimdTilingData, tilingData, tiling);
        IndexFillSimd::IndexFillSimdImpl<DTYPE_X, DTYPE_INDICES, DTYPE_VALUE> op(&tilingData, &tpipe);
        op.Init(x, y, indices, value);
        op.Process();
    }
#endif
}