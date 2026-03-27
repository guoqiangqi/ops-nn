/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
 
 /**
 * \file scatter_elements_with_sorted_tiling_key.h
 * \brief TilingKey definition for ScatterElementsWithSorted (arch35)
 *
 * TilingKey mapping (schMode):
 * - SCATTER_TPL_SCH_MODE_FLOAT    (0): float
 * - SCATTER_TPL_SCH_MODE_HALF     (1): half (float16)
 * - SCATTER_TPL_SCH_MODE_INT32    (2): int32
 * - SCATTER_TPL_SCH_MODE_INT64    (3): int64
 * - SCATTER_TPL_SCH_MODE_BFLOAT16 (4): bfloat16
 * - SCATTER_TPL_SCH_MODE_INT16    (5): int16
 * - SCATTER_TPL_SCH_MODE_INT8     (6): int8
 * - SCATTER_TPL_SCH_MODE_UINT8    (7): uint8
 *
 * All 8 modes active (same as arch32).
 */

#ifndef __SCATTER_ELEMENTS_WITH_SORTED_TILING_KEY_ARCH35_H__
#define __SCATTER_ELEMENTS_WITH_SORTED_TILING_KEY_ARCH35_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define SCATTER_TPL_SCH_MODE_FLOAT    0
#define SCATTER_TPL_SCH_MODE_HALF     1
#define SCATTER_TPL_SCH_MODE_INT32    2
#define SCATTER_TPL_SCH_MODE_INT64    3
#define SCATTER_TPL_SCH_MODE_BFLOAT16 4
#define SCATTER_TPL_SCH_MODE_INT16    5
#define SCATTER_TPL_SCH_MODE_INT8     6
#define SCATTER_TPL_SCH_MODE_UINT8    7

ASCENDC_TPL_ARGS_DECL(
    ScatterElementsWithSorted,
    ASCENDC_TPL_UINT_DECL(schMode, 8, ASCENDC_TPL_UI_LIST,
                          SCATTER_TPL_SCH_MODE_FLOAT,
                          SCATTER_TPL_SCH_MODE_HALF,
                          SCATTER_TPL_SCH_MODE_INT32,
                          SCATTER_TPL_SCH_MODE_INT64,
                          SCATTER_TPL_SCH_MODE_BFLOAT16,
                          SCATTER_TPL_SCH_MODE_INT16,
                          SCATTER_TPL_SCH_MODE_INT8,
                          SCATTER_TPL_SCH_MODE_UINT8));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
                             SCATTER_TPL_SCH_MODE_FLOAT,
                             SCATTER_TPL_SCH_MODE_HALF,
                             SCATTER_TPL_SCH_MODE_INT32,
                             SCATTER_TPL_SCH_MODE_INT64,
                             SCATTER_TPL_SCH_MODE_BFLOAT16,
                             SCATTER_TPL_SCH_MODE_INT16,
                             SCATTER_TPL_SCH_MODE_INT8,
                             SCATTER_TPL_SCH_MODE_UINT8)));

#endif // __SCATTER_ELEMENTS_WITH_SORTED_TILING_KEY_ARCH35_H__
