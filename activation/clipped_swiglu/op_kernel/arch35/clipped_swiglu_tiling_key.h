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
 * \file clipped_swiglu_tiling_key.h
 * \brief ClippedSwiglu tiling key declare for arch35 (910d / Ascend950)
 */

#ifndef _CLIPPED_SWIGLU_TILING_KEY_H_
#define _CLIPPED_SWIGLU_TILING_KEY_H_

#include "ascendc/host_api/tiling/template_argument.h"

#define CLIPPED_SWIGLU_TPL_KEY_DECL()                                                              \
    ASCENDC_TPL_UINT_DECL(isGroup, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_LIST, 0, 1),                  \
        ASCENDC_TPL_UINT_DECL(isInterleaved, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_LIST, 0, 1)

ASCENDC_TPL_ARGS_DECL(ClippedSwiglu, CLIPPED_SWIGLU_TPL_KEY_DECL());

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(isGroup, ASCENDC_TPL_UI_LIST, 0, 1),
        ASCENDC_TPL_UINT_SEL(isInterleaved, ASCENDC_TPL_UI_LIST, 0, 1)));

#endif
