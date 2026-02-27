/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file index_fill_apt.cpp
 * \brief
 */
#include "arch35/index_fill_simt.h"
#include "arch35/index_fill_struct.h"

#define INDEX_FILL_SIMT_INT32_TILING_KEY     10011
#define INDEX_FILL_SIMT_INT64_TILING_KEY     10012
#define INDEX_FILL_SIMD_TILING_KEY           10000

using namespace IndexFillNS;

extern "C" __global__ __aicore__ void index_fill(GM_ADDR x, GM_ADDR indices, GM_ADDR value, GM_ADDR y,
                                                 GM_ADDR workspace, GM_ADDR tiling) {
    AscendC::printf("------------------------index_fill_apt kernel enter---------");
    AscendC::TPipe tpipe;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(IndexFillTilingData);
    if (TILING_KEY_IS(INDEX_FILL_SIMT_INT32_TILING_KEY)) {
        // simt为全功能模板，保底模板
        REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 10011", IndexFillSimtTilingData);
        GET_TILING_DATA_WITH_STRUCT(IndexFillSimtTilingData, tilingData, tiling);
        IndexFillSimtImpl<DTYPE_X, DTYPE_INDICES, uint32_t> op(&tilingData, &tpipe);
        op.Init(x, y, indices, value);
        op.Process((__gm__ DTYPE_Y*)y);
    } else if (TILING_KEY_IS(INDEX_FILL_SIMT_INT64_TILING_KEY)) {
        REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 10012", IndexFillSimtTilingData);
        GET_TILING_DATA_WITH_STRUCT(IndexFillSimtTilingData, tilingData, tiling);
        IndexFillSimtImpl<DTYPE_X, DTYPE_INDICES, uint64_t> op(&tilingData, &tpipe);
        op.Init(x, y, indices, value);
        op.Process((__gm__ DTYPE_Y*)y);
    }
}
