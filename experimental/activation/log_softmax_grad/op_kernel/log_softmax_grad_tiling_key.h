/**
 * This program is free software, you can redistribute it and/or modify.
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
 * \brief LogSoftmaxGrad tiling key declare
 */

#ifndef LOG_SOFTMAX_GRAD_TILING_KEY_H_
#define LOG_SOFTMAX_GRAD_TILING_KEY_H_

#include "ascendc/host_api/tiling/template_argument.h"

/*
 * 调度模式枚举：
 *   - FP16 / FP32 / BF16 各一个模式
 *   - 这里也顺便提供 ELEMENTWISE_TPL_SCH_MODE_X 的别名，
 *     这样如果你的 tiling.cpp 里沿用了 add_example 写法（GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0)）
 *     也能正常工作。
 */
#define LOG_SOFTMAX_GRAD_TPL_SCH_MODE_FP16 0
#define LOG_SOFTMAX_GRAD_TPL_SCH_MODE_FP32 1
#define LOG_SOFTMAX_GRAD_TPL_SCH_MODE_BF16 2

#define ELEMENTWISE_TPL_SCH_MODE_0 LOG_SOFTMAX_GRAD_TPL_SCH_MODE_FP16
#define ELEMENTWISE_TPL_SCH_MODE_1 LOG_SOFTMAX_GRAD_TPL_SCH_MODE_FP32
#define ELEMENTWISE_TPL_SCH_MODE_2 LOG_SOFTMAX_GRAD_TPL_SCH_MODE_BF16

/*
 * 模板参数声明：
 *  - name: LogSoftmaxGrad
 *  - 参数：schMode（调度模式），用 2 bit 即可覆盖 0/1/2 三种取值
 */
ASCENDC_TPL_ARGS_DECL(
    LogSoftmaxGrad,
    ASCENDC_TPL_UINT_DECL(
        schMode,
        2,  // bit 宽度：2 bits 支持 0/1/2
        ASCENDC_TPL_UI_LIST,
        LOG_SOFTMAX_GRAD_TPL_SCH_MODE_FP16,
        LOG_SOFTMAX_GRAD_TPL_SCH_MODE_FP32,
        LOG_SOFTMAX_GRAD_TPL_SCH_MODE_BF16)
);

/*
 * 组合所有参数，构造最终的 tiling key 选择器
 */
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(
            schMode,
            ASCENDC_TPL_UI_LIST,
            LOG_SOFTMAX_GRAD_TPL_SCH_MODE_FP16,
            LOG_SOFTMAX_GRAD_TPL_SCH_MODE_FP32,
            LOG_SOFTMAX_GRAD_TPL_SCH_MODE_BF16)));

#endif  // LOG_SOFTMAX_GRAD_TILING_KEY_H_
