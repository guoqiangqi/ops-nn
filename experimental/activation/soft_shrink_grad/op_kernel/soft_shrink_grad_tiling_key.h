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
 * \file softshrink_grad_tiling_key.h
 * \brief Tiling template-argument declaration. schMode selects the compute dtype:
 *        0 -> half (float16), 1 -> float (float32), 2 -> bfloat16.
 */

#ifndef __SOFTSHRINKGRAD_TILING_KEY_H__
#define __SOFTSHRINKGRAD_TILING_KEY_H__

#include "soft_shrink_grad_tiling_data.h"
#include "ascendc/host_api/tiling/template_argument.h"

// bit width 2 covers the values {0, 1, 2}.
ASCENDC_TPL_ARGS_DECL(
    SoftShrinkGrad,
    ASCENDC_TPL_UINT_DECL(
        schMode, 2, ASCENDC_TPL_UI_LIST, SOFTSHRINKGRAD_TPL_SCH_MODE_0, SOFTSHRINKGRAD_TPL_SCH_MODE_1, SOFTSHRINKGRAD_TPL_SCH_MODE_2));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(
    schMode, ASCENDC_TPL_UI_LIST, SOFTSHRINKGRAD_TPL_SCH_MODE_0, SOFTSHRINKGRAD_TPL_SCH_MODE_1, SOFTSHRINKGRAD_TPL_SCH_MODE_2)));

#endif
