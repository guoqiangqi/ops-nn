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
 * \file gather_elements.cpp
 * \brief
 */
#include "gather_elements.h"

extern "C" __global__ __aicore__ void gather_elements(GM_ADDR x, GM_ADDR index, GM_ADDR y,
                                                       GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    REGISTER_TILING_DEFAULT(GatherElementsTilingData);
    GET_TILING_DATA_WITH_STRUCT(GatherElementsTilingData, tilingData, tiling);
    AscendC::TPipe tpipe;
    if constexpr (sizeof(DTYPE_INDEX) == 4) {
        AscendC::GatherElementsKernel<DTYPE_X, int32_t> op(x, index, y, workspace, tilingData, tpipe);
        op.Process();
    } else {
        AscendC::GatherElementsKernel<DTYPE_X, int64_t> op(x, index, y, workspace, tilingData, tpipe);
        op.Process();
    }
}
