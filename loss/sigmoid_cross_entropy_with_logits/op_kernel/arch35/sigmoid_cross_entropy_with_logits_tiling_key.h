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
 * \file sigmoid_cross_entropy_with_logits_tiling_key.h
 * \brief SigmoidCrossEntropyWithLogits 算子 Tiling Key 宏定义
 */

#ifndef SIGMOID_CROSS_ENTROPY_WITH_LOGITS_TILING_KEY_H
#define SIGMOID_CROSS_ENTROPY_WITH_LOGITS_TILING_KEY_H

#define TILING_KEY_SEL_FP32_NO_CAST 0
#define TILING_KEY_SEL_FP16_WITH_CAST 1
#define TILING_KEY_SEL_BF16_WITH_CAST 2

#define BIT_WIDTH 2

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(SigmoidCrossEntropyWithLogits, 
    ASCENDC_TPL_UINT_DECL(schMode, BIT_WIDTH, ASCENDC_TPL_UI_LIST, TILING_KEY_SEL_FP32_NO_CAST, TILING_KEY_SEL_FP16_WITH_CAST, TILING_KEY_SEL_BF16_WITH_CAST)
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, TILING_KEY_SEL_FP32_NO_CAST, TILING_KEY_SEL_FP16_WITH_CAST, TILING_KEY_SEL_BF16_WITH_CAST)
    )
);

#endif // SIGMOID_CROSS_ENTROPY_WITH_LOGITS_TILING_KEY_H
