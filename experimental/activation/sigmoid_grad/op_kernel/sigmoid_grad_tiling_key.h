/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sigmoid_grad_tiling_key.h
 * \brief sigmoid_grad tiling key declare
 */

#ifndef __SIGMOID_GRAD_TILING_KEY_H__
#define __SIGMOID_GRAD_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

// Tiling key modes for different data types
// Mode 0: FP16 (需要转换为FP32计算)
// Mode 1: FP32 (直接计算)
// Mode 2: BF16 (需要转换为FP32计算)
#define SIGMOID_GRAD_TPL_SCH_MODE_FP16 0
#define SIGMOID_GRAD_TPL_SCH_MODE_FP32 1
#define SIGMOID_GRAD_TPL_SCH_MODE_BF16 2

ASCENDC_TPL_ARGS_DECL(SigmoidGrad,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, 
                          SIGMOID_GRAD_TPL_SCH_MODE_FP16, 
                          SIGMOID_GRAD_TPL_SCH_MODE_FP32, 
                          SIGMOID_GRAD_TPL_SCH_MODE_BF16)
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, 
                             SIGMOID_GRAD_TPL_SCH_MODE_FP16, 
                             SIGMOID_GRAD_TPL_SCH_MODE_FP32, 
                             SIGMOID_GRAD_TPL_SCH_MODE_BF16)));

#endif
