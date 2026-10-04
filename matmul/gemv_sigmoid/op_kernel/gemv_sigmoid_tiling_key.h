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
 * \file gemv_sigmoid_tiling_key.h
 * \brief
 */

#ifndef GEMV_SIGMOID_TILING_KEY_H
#define GEMV_SIGMOID_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

#define GEMV_SIGMOID_TEMPLATE_BASIC 0

ASCENDC_TPL_ARGS_DECL(GemvSigmoid, ASCENDC_TPL_UINT_DECL(TEMPLATE_CUSTOM, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_LIST,
                                                         GEMV_SIGMOID_TEMPLATE_BASIC));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(TEMPLATE_CUSTOM, ASCENDC_TPL_UI_LIST,
                                                          GEMV_SIGMOID_TEMPLATE_BASIC)));

#endif // GEMV_SIGMOID_TILING_KEY_H
