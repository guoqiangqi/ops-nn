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
 * \file foreach_zero_inplace.cpp
 * \brief Ascend 950 kernel entry for foreach_zero_inplace.
 */
#include "foreach_zero_inplace_regbase.h"

using namespace ForeachZeroInplace;

template <typename T>
__aicore__ inline void ForeachZeroInplaceImpl(GM_ADDR x, GM_ADDR tiling, TPipe* tPipe)
{
    GET_TILING_DATA_WITH_STRUCT(ForeachSoloTilingDataRegbase, tilingDataIn, tiling);
    const ForeachSoloTilingDataRegbase* __restrict tilingData = &tilingDataIn;
    ForeachZeroInplaceRegbase<T, ForeachSoloTilingDataRegbase> op;
    op.Init(x, tilingData, tPipe);
    op.Process();
}

extern "C" __global__ __aicore__ void foreach_zero_inplace(GM_ADDR x, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    if (TILING_KEY_IS(FOREACH_TILING_KEY_HALF) || TILING_KEY_IS(FOREACH_TILING_KEY_FLOAT) ||
        TILING_KEY_IS(FOREACH_TILING_KEY_INT) || TILING_KEY_IS(FOREACH_TILING_KEY_BF16)) {
        ForeachZeroInplaceImpl<DTYPE_X>(x, tiling, &pipe);
    }
    pipe.Destroy();
}
