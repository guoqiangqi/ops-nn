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
 * \file clipped_swiglu_apt.cpp
 * \brief ClippedSwiglu kernel entry (regbase APT mode, arch35 / 910d / Ascend950)
 *
 * Dispatches to 4 tiling key branches (isGroup x isInterleaved).
 * DTYPE_X is passed through — dtype-specific logic is handled via
 * if constexpr (sizeof(inType) == sizeof(float)) inside the kernel.
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch35/clipped_swiglu_impl.h"
#include "arch35/clipped_swiglu_tiling_key.h"

using namespace ClippedSwigluOps;

#define CLIPPED_SWIGLU_TPL_IMPL(isGroupVal, isInterleavedVal)                                                 \
    ASCENDC_TPL_ARGS_SEL(                                                                                     \
        ASCENDC_TPL_UINT_SEL(isGroup, ASCENDC_TPL_UI_LIST, isGroupVal),                                       \
        ASCENDC_TPL_UINT_SEL(isInterleaved, ASCENDC_TPL_UI_LIST, isInterleavedVal))

extern "C" __global__ __aicore__ void clipped_swiglu(
    GM_ADDR x, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ClippedSwigluTilingData);
    GET_TILING_DATA_WITH_STRUCT(ClippedSwigluTilingData, tilingData, tiling);

    TPipe pipe;
    using inType = DTYPE_X;

    if constexpr (CLIPPED_SWIGLU_TPL_IMPL(0, 0)) {
        ClippedSwigluRegbase<inType, 0, 0> op(&tilingData, &pipe);
        op.Init(x, groupIndex, y);
        op.Process();
    }
    if constexpr (CLIPPED_SWIGLU_TPL_IMPL(0, 1)) {
        ClippedSwigluRegbase<inType, 0, 1> op(&tilingData, &pipe);
        op.Init(x, groupIndex, y);
        op.Process();
    }
    if constexpr (CLIPPED_SWIGLU_TPL_IMPL(1, 0)) {
        ClippedSwigluRegbase<inType, 1, 0> op(&tilingData, &pipe);
        op.Init(x, groupIndex, y);
        op.Process();
    }
    if constexpr (CLIPPED_SWIGLU_TPL_IMPL(1, 1)) {
        ClippedSwigluRegbase<inType, 1, 1> op(&tilingData, &pipe);
        op.Init(x, groupIndex, y);
        op.Process();
    }
}
