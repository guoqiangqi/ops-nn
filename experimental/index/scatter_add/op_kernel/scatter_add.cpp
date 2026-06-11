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
 * \file scatter_add.cpp
 * \brief ScatterAdd kernel entry.
 */

#include "scatter_add.h"

#if defined(__CCE_KT_TEST__) && !defined(GET_TILING_DATA_WITH_STRUCT)
#define GET_TILING_DATA_WITH_STRUCT(tilingStruct, tilingData, tilingArg) \
    tilingStruct tilingData = *reinterpret_cast<tilingStruct*>(tilingArg)
#endif

template <uint32_t schMode>
__aicore__ inline void scatter_add_impl(GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR out, GM_ADDR workspace,
                                        GM_ADDR tiling)
{
    (void)workspace;
    REGISTER_TILING_DEFAULT(ScatterAddTilingData);
    GET_TILING_DATA_WITH_STRUCT(ScatterAddTilingData, tilingData, tiling);
    NsScatterAdd::ScatterAdd<DTYPE_SELF, DTYPE_INDEX> op;
    op.Init(var, indices, updates, out, &tilingData);
    op.Process();
}

template <uint32_t schMode>
__global__ __aicore__ void scatter_add(GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR out, GM_ADDR workspace,
                                       GM_ADDR tiling)
{
    scatter_add_impl<schMode>(var, indices, updates, out, workspace, tiling);
}

template <uint32_t schMode>
__global__ __aicore__ void scatter_add_custom(GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR out,
                                              GM_ADDR workspace, GM_ADDR tiling)
{
    scatter_add_impl<schMode>(var, indices, updates, out, workspace, tiling);
}
