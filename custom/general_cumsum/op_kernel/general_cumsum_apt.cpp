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
 * \file general_cumsum_apt.cpp
 * \brief kernel entry for general_cumsum
 */
#include "arch35/general_cumsum_simt.h"

enum class GeneralCumsumTilingKey : uint32_t {
    TILING_KEY_DEFAULT = 0,
};

/* schMode encodes scene (R007), dtype auto-instantiated via DTYPE_X / DTYPE_Y (R004) */
template <uint32_t schMode>
__global__ __aicore__ void general_cumsum(
    GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(GeneralCumsumTilingData);
    GET_TILING_DATA_WITH_STRUCT(GeneralCumsumTilingData, tilingData, tiling);

    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAlloc;

    if constexpr (schMode == SCH_MODE_INNERMOST) {
        NsGeneralCumsum::ProcessInnermost<DTYPE_X, DTYPE_Y>(x, y, tiling, &tilingData, ubAlloc);
    } else {
        NsGeneralCumsum::ProcessOuter<DTYPE_X, DTYPE_Y>(x, y, tiling, &tilingData, ubAlloc);
    }
}
