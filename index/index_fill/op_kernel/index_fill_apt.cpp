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
 * \file index_fill_apt.cpp
 * \brief
 */
#include "arch35/index_fill_simt.h"
#include "arch35/index_fill_simd.h"
#include "arch35/index_fill_struct.h"

#define INDEX_FILL_SIMT_TILING_KEY           10011
#define INDEX_FILL_SIMD_TILING_KEY           10000

using namespace IndexFillNS;
static constexpr int64_t B8 = 1;

template <typename T>
struct ComputeTypeGet {
    using type = typename std::conditional<sizeof(T) == B8, int8_t, T>::type;
};

extern "C" __global__ __aicore__ void index_fill(GM_ADDR x, GM_ADDR indices, GM_ADDR value, GM_ADDR y,
                                                 GM_ADDR workspace, GM_ADDR tiling) {
    using xType = typename ComputeTypeGet<DTYPE_X>::type;
    AscendC::TPipe tpipe;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(IndexFillTilingData);
    if (TILING_KEY_IS(INDEX_FILL_SIMT_TILING_KEY)) {
        // simt为全功能模板，保底模板
        REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 10011", IndexFillSimtTilingData);
        GET_TILING_DATA_WITH_STRUCT(IndexFillSimtTilingData, tilingData, tiling);
        IndexFillSimtImpl<xType, DTYPE_INDICES> op(&tilingData, &tpipe);
        op.Init(x, y, indices, value, );
        op.Process();
    } else if (TILING_KEY_IS(INDEX_FILL_SIMD_TILING_KEY)) {
        REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 10000", IndexFillSimdTilingData);
        GET_TILING_DATA_WITH_STRUCT(IndexFillSimdTilingData, tilingData, tiling);
        IndexFillSimdImpl<xType, DTYPE_INDICES> op(tilingData, tpipe);
        op.Init(x, indices, value, y, workspace);
        op.Process();
    }
}