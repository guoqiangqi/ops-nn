/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
* This program is free software, you can redistribute it and/or modify it under the terms and conditions of
* CANN Open Software License Agreement Version 2.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef __HARD_SWISH_V2_TILING_KEY_H__
#define __HARD_SWISH_V2_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define HARDSWISH_TPL_DTYPE_FP16 1
#define HARDSWISH_TPL_DTYPE_BF16 2
#define HARDSWISH_TPL_DTYPE_FP32 3
#define HARDSWISH_TPL_SCH_MODE_0 0
#define HARDSWISH_TPL_SCH_MODE_1 1

ASCENDC_TPL_ARGS_DECL(
    HardSwishV2,
    ASCENDC_TPL_UINT_DECL(
        schMode, 1, ASCENDC_TPL_UI_LIST, HARDSWISH_TPL_SCH_MODE_0, HARDSWISH_TPL_SCH_MODE_1),
    ASCENDC_TPL_DTYPE_DECL(dType, HARDSWISH_TPL_DTYPE_FP16, HARDSWISH_TPL_DTYPE_BF16, HARDSWISH_TPL_DTYPE_FP32));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(
        schMode, ASCENDC_TPL_UI_LIST, HARDSWISH_TPL_SCH_MODE_0, HARDSWISH_TPL_SCH_MODE_1),
    ASCENDC_TPL_DTYPE_SEL(dType, HARDSWISH_TPL_DTYPE_FP16, HARDSWISH_TPL_DTYPE_BF16, HARDSWISH_TPL_DTYPE_FP32)));

#endif // __HARD_SWISH_V2_TILING_KEY_H__
