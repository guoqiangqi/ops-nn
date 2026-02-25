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
 * \file log_softmax_grad_tiling_key.h
 * \brief LogSoftmaxGrad tiling key declaration
 *
 * TilingKey is used for caching tiling results. Same key means same tiling parameters.
 */

#ifndef __LOG_SOFTMAX_GRAD_TILING_KEY_H__
#define __LOG_SOFTMAX_GRAD_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

// Schedule modes for different optimization strategies
#define LOG_SOFTMAX_GRAD_SCH_MODE_0 0  // Standard mode
#define LOG_SOFTMAX_GRAD_SCH_MODE_1 1  // Optimized mode (future extension)

// Helper macro for getting tiling key
#define GET_TPL_TILING_KEY(schMode) (schMode)

ASCENDC_TPL_ARGS_DECL(
    LogSoftmaxGrad,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST,
                          LOG_SOFTMAX_GRAD_SCH_MODE_0, LOG_SOFTMAX_GRAD_SCH_MODE_1));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
                         LOG_SOFTMAX_GRAD_SCH_MODE_0, LOG_SOFTMAX_GRAD_SCH_MODE_1)));

#endif  // __LOG_SOFTMAX_GRAD_TILING_KEY_H__
