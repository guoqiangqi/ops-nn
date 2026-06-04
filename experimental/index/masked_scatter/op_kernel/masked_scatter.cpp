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
 * \file masked_scatter.cpp
 * \brief kernel entry of masked_scatter
 */
#include "masked_scatter.h"

template <uint32_t schMode>
__global__ __aicore__ void masked_scatter(GM_ADDR x, GM_ADDR mask, GM_ADDR updates, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    (void)tiling;
    auto paraBase = reinterpret_cast<__gm__ int64_t*>(get_para_base());
    MaskedScatterTilingData tilingData{
        paraBase[6],
        paraBase[7],
        paraBase[8],
        paraBase[9],
    };
    NsMaskedScatter::MaskedScatter<DTYPE_X> op;
    op.Init(x, mask, updates, y, &tilingData);
    op.Process();
}
