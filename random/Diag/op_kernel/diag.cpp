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
 * \file diag.cpp
 * \brief kernel entry for Diag operator
 */

#include "arch35/diag_simt.h"

enum class DiagTilingKey : uint32_t {
    TILING_KEY_FP32 = 0,
    TILING_KEY_FP16 = 1,
    TILING_KEY_INT32 = 2,
};

template <uint32_t schMode>
__global__ __aicore__ void diag(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(DiagTilingData);
    GET_TILING_DATA_WITH_STRUCT(DiagTilingData, tilingData, tiling);
    
    if constexpr (schMode == static_cast<uint32_t>(DiagTilingKey::TILING_KEY_FP32)) {
        NsDiag::Process<float>(x, y, &tilingData);
    }
    
    if constexpr (schMode == static_cast<uint32_t>(DiagTilingKey::TILING_KEY_FP16)) {
        NsDiag::Process<half>(x, y, &tilingData);
    }
    
    if constexpr (schMode == static_cast<uint32_t>(DiagTilingKey::TILING_KEY_INT32)) {
        NsDiag::Process<int32_t>(x, y, &tilingData);
    }
}