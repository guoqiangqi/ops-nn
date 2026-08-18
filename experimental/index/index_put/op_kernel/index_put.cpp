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
 * \file index_put.cpp
 * \brief IndexPut kernel entry (single operator, 910b)
 *        Entry pattern aligned with masked_scatter (template <uint32_t schMode> +
 *        REGISTER_TILING_DEFAULT + GET_TILING_DATA_WITH_STRUCT + DTYPE_X/DTYPE_INDICES macros from opc).
 */

#include "index_put.h"

template <uint32_t schMode = 0>
__global__ __aicore__ void index_put(GM_ADDR inputX, GM_ADDR value, GM_ADDR indexedSizes,
                                     GM_ADDR indexedStrides, GM_ADDR indices, GM_ADDR output,
                                     GM_ADDR workspace, GM_ADDR tiling)
{
    (void)schMode;
    if (workspace == nullptr) {
        return;
    }
    AscendC::SetSysWorkspace(workspace);
    REGISTER_TILING_DEFAULT(IndexPutTilingData);
    GET_TILING_DATA_WITH_STRUCT(IndexPutTilingData, tilingData, tiling);

    if (tilingData.accumulateMode) {
        // accumulate=True: atomic add (fp16/bf16/int8 already upcast by host)
        IndexPut::KernelIndex<DTYPE_X, IndexPut::IndexPutAdd<DTYPE_X>, DTYPE_INDICES> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, &tilingData, value);
        op.Process();
    } else {
        // accumulate=False: replace
        IndexPut::KernelIndex<DTYPE_X, IndexPut::IndexPutAssign<DTYPE_X>, DTYPE_INDICES> op;
        op.Init(output, inputX, indexedSizes, indexedStrides, indices, &tilingData, value);
        op.Process();
    }
}
