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
 * \file l2_normalize.cpp
 * \brief L2Normalize kernel entry (arch35 / Ascend950).
 *
 * The framework defines DTYPE_X for the x/y dtype and compiles one binary per dtype variant
 * (fp16 / fp32); the templates are specialized on that macro. The schMode template argument
 * distinguishes reduction shape, load form and the empty path.
 */
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "arch35/l2_normalize_regbase_full_load.h"
#include "arch35/l2_normalize_regbase_split_d.h"
#include "arch35/l2_normalize_regbase_strided.h"
#include "arch35/l2_normalize_regbase_elementwise.h"
#include "arch35/l2_normalize_empty.h"
#include "arch35/l2_normalize_tiling_key.h"

template <uint32_t schMode>
__global__ __aicore__ void l2_normalize(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(L2NormalizeTilingData);
    GET_TILING_DATA_WITH_STRUCT(L2NormalizeTilingData, tilingDataIn, tiling);
    const L2NormalizeTilingData* __restrict tilingData = &tilingDataIn;
    AscendC::TPipe pipe;

    if constexpr (schMode == L2N_MODE_EMPTY) {
        L2Normalize::L2NormalizeEmpty op(&pipe, tilingData);
        op.Init(y);
        op.Process();
    } else if constexpr (schMode == L2N_MODE_FULL_LOAD) {
        L2Normalize::RegbaseFullLoad<DTYPE_X> op(&pipe, tilingData);
        op.Init(x, y);
        op.Process();
    } else if constexpr (schMode == L2N_MODE_SPLIT_D) {
        L2Normalize::RegbaseSplitD<DTYPE_X> op(&pipe, tilingData);
        op.Init(x, y);
        op.Process();
    } else if constexpr (schMode == L2N_MODE_STRIDED) {
        L2Normalize::RegbaseStrided<DTYPE_X> op(&pipe, tilingData);
        op.Init(x, y);
        op.Process();
    } else if constexpr (schMode == L2N_MODE_ELEMENTWISE) {
        L2Normalize::RegbaseElementwise<DTYPE_X> op(&pipe, tilingData);
        op.Init(x, y);
        op.Process();
    }
}
