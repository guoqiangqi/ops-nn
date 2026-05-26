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
 * \file foreach_add_list_tiling_key.h
 * \brief Tiling key declarations for foreach_add_list operator.
 */

#ifndef FOREACH_ADD_LIST_TILING_KEY_H
#define FOREACH_ADD_LIST_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

#define FOREACH_ADD_LIST_TPL_SCH_MODE_FLOAT16  1
#define FOREACH_ADD_LIST_TPL_SCH_MODE_FLOAT32  2
#define FOREACH_ADD_LIST_TPL_SCH_MODE_INT32    3
#define FOREACH_ADD_LIST_TPL_SCH_MODE_BFLOAT16 4

ASCENDC_TPL_ARGS_DECL(
    ForeachAddList,
    ASCENDC_TPL_UINT_DECL(schMode, 8, ASCENDC_TPL_UI_LIST,
        FOREACH_ADD_LIST_TPL_SCH_MODE_FLOAT16,
        FOREACH_ADD_LIST_TPL_SCH_MODE_FLOAT32,
        FOREACH_ADD_LIST_TPL_SCH_MODE_INT32,
        FOREACH_ADD_LIST_TPL_SCH_MODE_BFLOAT16));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
        FOREACH_ADD_LIST_TPL_SCH_MODE_FLOAT16,
        FOREACH_ADD_LIST_TPL_SCH_MODE_FLOAT32,
        FOREACH_ADD_LIST_TPL_SCH_MODE_INT32,
        FOREACH_ADD_LIST_TPL_SCH_MODE_BFLOAT16)));

#endif // FOREACH_ADD_LIST_TILING_KEY_H
