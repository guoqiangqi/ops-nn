/**
 * This file is part of the OpenBOAT project at Nanjing University of Information Science & Technology(NUIST)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group,  Nanjing University of Information Science & Technology(NUIST).
 * All Rights Reserved.
 *
 * Authors (accounts):

 * - Yu Wenbin <@yu-fachen>
 * - Liang Ke <@gcw_QGCmxkgB>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file softmax_grad_tiling_key.h
 * \brief softmax_grad tiling key declare
 */
    #ifndef SOFTMAX_GRAD_TILING_KEY_H
    #define SOFTMAX_GRAD_TILING_KEY_H

    #include "ascendc/host_api/tiling/template_argument.h"

    #define SOFTMAX_GRAD_TPL_SCH_MODE_FP16 0
    #define SOFTMAX_GRAD_TPL_SCH_MODE_FP32 1
    #define SOFTMAX_GRAD_TPL_SCH_MODE_BF16 2

    ASCENDC_TPL_ARGS_DECL(SoftmaxGrad,
        ASCENDC_TPL_UINT_DECL(schMode, 2, ASCENDC_TPL_UI_LIST,
            SOFTMAX_GRAD_TPL_SCH_MODE_FP16,
            SOFTMAX_GRAD_TPL_SCH_MODE_FP32,
            SOFTMAX_GRAD_TPL_SCH_MODE_BF16)
    );

    ASCENDC_TPL_SEL(
        ASCENDC_TPL_ARGS_SEL(
            ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
                SOFTMAX_GRAD_TPL_SCH_MODE_FP16,
                SOFTMAX_GRAD_TPL_SCH_MODE_FP32,
                SOFTMAX_GRAD_TPL_SCH_MODE_BF16)));

    #endif // SOFTMAX_GRAD_TILING_KEY_H
