/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file log_softmax_grad_tiling_key.h
 * \brief log_softmax_grad tiling key declare
 */

#ifndef __LOG_SOFTMAX_GRAD_TILING_KEY_H__
#define __LOG_SOFTMAX_GRAD_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

/* Mode场景定义 */
#define DIM1_GT_1 0
#define DIM1_EQ_1 1

/* 模板参数 */
ASCENDC_TPL_ARGS_DECL(LogSoftmaxGrad,
                      ASCENDC_TPL_UINT_DECL(DIM1_MODE, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_LIST, DIM1_GT_1, DIM1_EQ_1));

/* 模板参数组合 */
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(DIM1_MODE, ASCENDC_TPL_UI_LIST, DIM1_GT_1, DIM1_EQ_1)));

#endif