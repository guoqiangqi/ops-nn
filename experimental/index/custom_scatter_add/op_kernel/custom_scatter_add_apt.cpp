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
 * \file custom_scatter_add_apt.cpp
 * \brief kernel entry for custom_scatter_add
 */

#include "arch35/custom_scatter_add_simt.h"

template <uint32_t countMode, uint32_t shapeMode, uint32_t keyDtype>
__global__ __aicore__ void custom_scatter_add(
    GM_ADDR var, GM_ADDR index, GM_ADDR src,
    GM_ADDR var_out, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(CustomScatterAddTilingData);
    GET_TILING_DATA_WITH_STRUCT(CustomScatterAddTilingData, tilingData, tiling);

    constexpr bool isSubset = (shapeMode == SCATTER_ADD_SHAPE_SUBSET);

    if constexpr (keyDtype == SCATTER_ADD_KEY_I16) {
        if constexpr (countMode == SCATTER_ADD_COUNT_U32) {
            NsScatterAdd::Process<DTYPE_VAR, DTYPE_INDEX, uint32_t, isSubset, int16_t>(
                var, index, src, var_out, workspace, &tilingData);
        } else {
            NsScatterAdd::Process<DTYPE_VAR, DTYPE_INDEX, int64_t, isSubset, int16_t>(
                var, index, src, var_out, workspace, &tilingData);
        }
    } else if constexpr (keyDtype == SCATTER_ADD_KEY_I32) {
        if constexpr (countMode == SCATTER_ADD_COUNT_U32) {
            NsScatterAdd::Process<DTYPE_VAR, DTYPE_INDEX, uint32_t, isSubset, int32_t>(
                var, index, src, var_out, workspace, &tilingData);
        } else {
            NsScatterAdd::Process<DTYPE_VAR, DTYPE_INDEX, int64_t, isSubset, int32_t>(
                var, index, src, var_out, workspace, &tilingData);
        }
    } else {
        if constexpr (countMode == SCATTER_ADD_COUNT_U32) {
            NsScatterAdd::Process<DTYPE_VAR, DTYPE_INDEX, uint32_t, isSubset, int64_t>(
                var, index, src, var_out, workspace, &tilingData);
        } else {
            NsScatterAdd::Process<DTYPE_VAR, DTYPE_INDEX, int64_t, isSubset, int64_t>(
                var, index, src, var_out, workspace, &tilingData);
        }
    }
}
