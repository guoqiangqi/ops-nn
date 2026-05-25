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
 * \file general_topk_apt.cpp
 * \brief kernel entry for general_topk — 8 tiling keys (4 scene × 2 sliceSize)
 */

#include "arch35/general_topk_simt.h"

template <uint32_t schMode, bool isLargeSlice>
__global__ __aicore__ void general_topk(GM_ADDR x, GM_ADDR values, GM_ADDR indices,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(GeneralTopkTilingData);
    GET_TILING_DATA_WITH_STRUCT(GeneralTopkTilingData, tilingData, tiling);

    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);

    if constexpr (schMode == TOPK_SCH_MODE_LARGEST_SORTED && !isLargeSlice)
        NsGeneralTopk::Process<DTYPE_X, true, true, false>(x, values, indices, userWorkspace, &tilingData);
    else if constexpr (schMode == TOPK_SCH_MODE_LARGEST_SORTED && isLargeSlice)
        NsGeneralTopk::Process<DTYPE_X, true, true, true>(x, values, indices, userWorkspace, &tilingData);
    else if constexpr (schMode == TOPK_SCH_MODE_LARGEST_UNSORTED && !isLargeSlice)
        NsGeneralTopk::Process<DTYPE_X, true, false, false>(x, values, indices, userWorkspace, &tilingData);
    else if constexpr (schMode == TOPK_SCH_MODE_LARGEST_UNSORTED && isLargeSlice)
        NsGeneralTopk::Process<DTYPE_X, true, false, true>(x, values, indices, userWorkspace, &tilingData);
    else if constexpr (schMode == TOPK_SCH_MODE_SMALLEST_SORTED && !isLargeSlice)
        NsGeneralTopk::Process<DTYPE_X, false, true, false>(x, values, indices, userWorkspace, &tilingData);
    else if constexpr (schMode == TOPK_SCH_MODE_SMALLEST_SORTED && isLargeSlice)
        NsGeneralTopk::Process<DTYPE_X, false, true, true>(x, values, indices, userWorkspace, &tilingData);
    else if constexpr (schMode == TOPK_SCH_MODE_SMALLEST_UNSORTED && !isLargeSlice)
        NsGeneralTopk::Process<DTYPE_X, false, false, false>(x, values, indices, userWorkspace, &tilingData);
    else
        NsGeneralTopk::Process<DTYPE_X, false, false, true>(x, values, indices, userWorkspace, &tilingData);
}
