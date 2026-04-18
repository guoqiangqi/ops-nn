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
 * \file fused_bias_leaky_relu_tiling_key.h
 * \brief fused_bias_leaky_relu tiling key declare
 */

#ifndef FUSED_BIAS_LEAKY_RELU_TILING_KEY_H
#define FUSED_BIAS_LEAKY_RELU_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

#define FUSED_BIAS_LEAKY_RELU_TPL_SCH_MODE_0 0
#define FUSED_BIAS_LEAKY_RELU_TPL_SCH_MODE_1 1

ASCENDC_TPL_ARGS_DECL(
    FusedBiasLeakyRelu,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, FUSED_BIAS_LEAKY_RELU_TPL_SCH_MODE_0, FUSED_BIAS_LEAKY_RELU_TPL_SCH_MODE_1));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, FUSED_BIAS_LEAKY_RELU_TPL_SCH_MODE_0, FUSED_BIAS_LEAKY_RELU_TPL_SCH_MODE_1)));

#endif // FUSED_BIAS_LEAKY_RELU_TILING_KEY_H