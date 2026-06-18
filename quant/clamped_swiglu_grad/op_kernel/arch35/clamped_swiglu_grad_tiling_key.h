/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file clamped_swiglu_grad_tiling_key.h
 * \brief ClampedSwigluGrad TilingKey definition (arch35, Ascend950)
 */

#ifndef __CLAMPED_SWIGLU_GRAD_TILING_KEY_H__
#define __CLAMPED_SWIGLU_GRAD_TILING_KEY_H__

#include <cstdint>
#include "graph/c_types.h"
#include "ascendc/host_api/tiling/template_argument.h"

namespace ClampedSwigluGradOps {

#define TPL_REGBASE_KERNEL 0
#define TPL_SIMT_KERNEL 1

struct ClampedSwigluGradTilingData {
    int64_t coreNumAll;
    int64_t totalRows;
    int64_t H;
    int64_t blkH;
    int64_t splitHidden;
    float clampLimit;
    int64_t blockFactor;
    int64_t groupIndexG;
    int64_t ubChunkH;
    int64_t numChunksPerRow;
};

} // namespace ClampedSwigluGradOps

ASCENDC_TPL_ARGS_DECL(
    ClampedSwigluGrad,
    ASCENDC_TPL_UINT_DECL(schMode, 2, ASCENDC_TPL_UI_LIST, TPL_REGBASE_KERNEL, TPL_SIMT_KERNEL),
    ASCENDC_TPL_BOOL_DECL(hasClamp, 0, 1),
    ASCENDC_TPL_BOOL_DECL(isWeight, 0, 1),
    ASCENDC_TPL_BOOL_DECL(isYOrigin, 0, 1),
    ASCENDC_TPL_BOOL_DECL(isGroupIndex, 0, 1));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, TPL_REGBASE_KERNEL),
        ASCENDC_TPL_BOOL_SEL(hasClamp, 0, 1),
        ASCENDC_TPL_BOOL_SEL(isWeight, 0, 1),
        ASCENDC_TPL_BOOL_SEL(isYOrigin, 0, 1),
        ASCENDC_TPL_BOOL_SEL(isGroupIndex, 0, 1),
        ASCENDC_TPL_TILING_STRUCT_SEL(ClampedSwigluGradTilingData),
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, TPL_SIMT_KERNEL),
        ASCENDC_TPL_BOOL_SEL(hasClamp, 0, 1),
        ASCENDC_TPL_BOOL_SEL(isWeight, 0, 1),
        ASCENDC_TPL_BOOL_SEL(isYOrigin, 0),
        ASCENDC_TPL_BOOL_SEL(isGroupIndex, 0, 1),
        ASCENDC_TPL_TILING_STRUCT_SEL(ClampedSwigluGradTilingData),
    )
);

#endif // __CLAMPED_SWIGLU_GRAD_TILING_KEY_H__
