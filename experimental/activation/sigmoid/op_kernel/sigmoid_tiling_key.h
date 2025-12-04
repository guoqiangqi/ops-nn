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
 * \file sigmoid_tiling_key.h
 * \brief sigmoid tiling key declare
*/
#include "ascendc/host_api/tiling/template_argument.h"

#define SOC_310P 0
#define SOC_910 1
#define SOC_910B 2
#define SOC_910_93 3
#define SOC_OTHERS 255

ASCENDC_TPL_ARGS_DECL(
    Sigmoid,
    ASCENDC_TPL_UINT_DECL(SOC_VERSION, 8, ASCENDC_TPL_UI_LIST, 
    SOC_310P, 
    SOC_910, 
    SOC_910B,
    SOC_910_93,
    SOC_OTHERS));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(SOC_VERSION, ASCENDC_TPL_UI_LIST,
    SOC_310P, 
    SOC_910, 
    SOC_910B,
    SOC_910_93,
    SOC_OTHERS)
    ),
);