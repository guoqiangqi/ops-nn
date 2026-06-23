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
 * \file sparse_apply_adagrad_v2_apt.cpp
 * \brief Kernel entry for sparse_apply_adagrad_v2 operator
 */

#include "arch35/sparse_apply_adagrad_v2_simt.h"

// 原地更新算子：Output 与 Input 名称重复(var, accum)，kernel 入口中 Output 参数加 _out 后缀
template <uint32_t schMode>
__global__ __aicore__ void sparse_apply_adagrad_v2(
    GM_ADDR var, GM_ADDR accum, GM_ADDR lr, GM_ADDR epsilon,
    GM_ADDR grad, GM_ADDR indices,
    GM_ADDR var_out, GM_ADDR accum_out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SparseApplyAdagradV2TilingData);
    GET_TILING_DATA_WITH_STRUCT(SparseApplyAdagradV2TilingData, tilingData, tiling);

    if constexpr (schMode == SPARSE_ADAGRAD_V2_SCH_MODE_0) {
        NsSparseApplyAdagradV2::Process<DTYPE_VAR, DTYPE_INDICES>(
            var, accum, lr, epsilon, grad, indices, &tilingData);
    }
}
