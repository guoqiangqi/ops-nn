/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quantize_tiling_key.h
 * \brief Quantize算子Tiling Key定义
 */

#ifndef __QUANTIZE_TILING_KEY_H__
#define __QUANTIZE_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define QUANTIZE_TPL_SCH_MODE_FP32 0
#define QUANTIZE_TPL_SCH_MODE_FP16 1
#define QUANTIZE_TPL_SCH_MODE_BF16 2

#define QUANTIZE_TPL_OUT_INT8 0
#define QUANTIZE_TPL_OUT_UINT8 1
#define QUANTIZE_TPL_OUT_INT32 2

ASCENDC_TPL_ARGS_DECL(
    Quantize,
    ASCENDC_TPL_UINT_DECL(schMode, 2, ASCENDC_TPL_UI_LIST,
        QUANTIZE_TPL_SCH_MODE_FP32, QUANTIZE_TPL_SCH_MODE_FP16, QUANTIZE_TPL_SCH_MODE_BF16),
    ASCENDC_TPL_UINT_DECL(outMode, 2, ASCENDC_TPL_UI_LIST,
        QUANTIZE_TPL_OUT_INT8, QUANTIZE_TPL_OUT_UINT8, QUANTIZE_TPL_OUT_INT32));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
        QUANTIZE_TPL_SCH_MODE_FP32, QUANTIZE_TPL_SCH_MODE_FP16, QUANTIZE_TPL_SCH_MODE_BF16),
    ASCENDC_TPL_UINT_SEL(outMode, ASCENDC_TPL_UI_LIST,
        QUANTIZE_TPL_OUT_INT8, QUANTIZE_TPL_OUT_UINT8, QUANTIZE_TPL_OUT_INT32)));

#endif
