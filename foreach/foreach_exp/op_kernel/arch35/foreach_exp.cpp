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
 * \file foreach_exp.cpp
 * \brief kernel entry for foreach_exp
 */

#include "foreach_exp_simt.h"

enum class ForeachExpTilingKey : uint32_t {
    TILING_KEY_FLOAT = 0,
    TILING_KEY_FLOAT16 = 1,
    TILING_KEY_BF16 = 2,
    TILING_KEY_INT16 = 3,
    TILING_KEY_INT8 = 4,
    TILING_KEY_UINT8 = 5,
};

template <uint32_t schMode>
__aicore__ inline void ForeachExpDispatch(GM_ADDR x, GM_ADDR y, const ForeachExpTilingHeader* tilingHeader,
                                          GM_ADDR tiling, const ForeachExpTilingData* fullTiling)
{
    if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_FLOAT)) {
        NsForeachExp::Process<float, float>(x, y, tilingHeader, tiling, fullTiling);
    } else if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_FLOAT16)) {
        NsForeachExp::Process<half, half>(x, y, tilingHeader, tiling, fullTiling);
    } else if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_BF16)) {
        NsForeachExp::Process<bfloat16_t, bfloat16_t>(x, y, tilingHeader, tiling, fullTiling);
    } else if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_INT16)) {
        NsForeachExp::Process<int16_t, float>(x, y, tilingHeader, tiling, fullTiling);
    } else if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_INT8)) {
        NsForeachExp::Process<int8_t, float>(x, y, tilingHeader, tiling, fullTiling);
    } else if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_UINT8)) {
        NsForeachExp::Process<uint8_t, float>(x, y, tilingHeader, tiling, fullTiling);
    }
}

template <uint32_t schMode>
__global__ __aicore__ void foreach_exp(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ForeachExpTilingData);
    GET_TILING_DATA_WITH_STRUCT(ForeachExpTilingHeader, tilingHeader, tiling);

    if (tilingHeader.useTensorOwned != 0) {
        // The tensor-owned VF reads the prefix from GM itself, so only the header is copied.
        ForeachExpDispatch<schMode>(x, y, &tilingHeader, tiling, nullptr);
        return;
    }
    GET_TILING_DATA_WITH_STRUCT(ForeachExpTilingData, fullTiling, tiling);
    ForeachExpDispatch<schMode>(x, y, &fullTiling.header, tiling, &fullTiling);
}
