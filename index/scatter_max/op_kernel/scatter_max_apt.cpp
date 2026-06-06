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
 * \file scatter_max_apt.cpp
 * \brief ScatterMax kernel entry
 */

#include "arch35/scatter_max_simt.h"

enum class ScatterMaxTilingKey : uint32_t {
    TILING_KEY_DEFAULT = 0,
};

template <uint32_t schMode>
__global__ __aicore__ void scatter_max(GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
                                        GM_ADDR var_out, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ScatterMaxTilingData);
    GET_TILING_DATA_WITH_STRUCT(ScatterMaxTilingData, tilingData, tiling);

    if constexpr (schMode == static_cast<uint32_t>(ScatterMaxTilingKey::TILING_KEY_DEFAULT)) {
        NsScatterMax::Process<DTYPE_VAR, DTYPE_INDICES>(var, indices, updates, workspace, tiling);
    }
}