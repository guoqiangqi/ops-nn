/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SIGMOID_CUSTOM_TILING_KEY_H
#define SIGMOID_CUSTOM_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

#define SIGMOID_CUSTOM_SCH_MODE_FP32 0
#define SIGMOID_CUSTOM_SCH_MODE_FP16 1
#define SIGMOID_CUSTOM_SCH_MODE_BF16 2
#define SIGMOID_CUSTOM_SCH_MODE_FUSED_ADD 3

ASCENDC_TPL_ARGS_DECL(
    SigmoidCustom,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST,
        SIGMOID_CUSTOM_SCH_MODE_FP32,
        SIGMOID_CUSTOM_SCH_MODE_FP16,
        SIGMOID_CUSTOM_SCH_MODE_BF16,
        SIGMOID_CUSTOM_SCH_MODE_FUSED_ADD));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
        SIGMOID_CUSTOM_SCH_MODE_FP32,
        SIGMOID_CUSTOM_SCH_MODE_FP16,
        SIGMOID_CUSTOM_SCH_MODE_BF16,
        SIGMOID_CUSTOM_SCH_MODE_FUSED_ADD)));

#endif // SIGMOID_CUSTOM_TILING_KEY_H
