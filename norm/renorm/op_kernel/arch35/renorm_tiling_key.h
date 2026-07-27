/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root directory of the software repository for the full text of the License.
 */

#ifndef __RENORM_TILING_KEY_H__
#define __RENORM_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

// 模板编号
// 0: Template A (SM-CT) - Slice-Major Continuous Single-Level  [已实现]
// 1: Template B (SM-TL) - Slice-Major Continuous Two-Level     [预留]
// 2: Template C (SM-CR) - Slice-Major Cross-Core Reduction     [预留]
// 3: Template D (SM-ST) - Slice-Major Stride                   [预留]
// 4: Template E (BM-VD) - Block-Major Vector Direct            [待实现]
// 5: Template F (BM-VG) - Block-Major Vector Grouped           [预留]

ASCENDC_TPL_ARGS_DECL(Renorm,
    ASCENDC_TPL_DATATYPE_DECL(D_T_X, C_DT_FLOAT, C_DT_FLOAT16, C_DT_BF16, ASCENDC_TPL_INPUT(0)),
    ASCENDC_TPL_UINT_DECL(TEMPLATE, 8, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3, 4, 5)
);

ASCENDC_TPL_SEL(
    // TEMPLATE=0 (Template A: SM-CT, Slice-Major Continuous Single-Level)
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT),
        ASCENDC_TPL_UINT_SEL(TEMPLATE, ASCENDC_TPL_UI_LIST, 0)),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT16),
        ASCENDC_TPL_UINT_SEL(TEMPLATE, ASCENDC_TPL_UI_LIST, 0)),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_BF16),
        ASCENDC_TPL_UINT_SEL(TEMPLATE, ASCENDC_TPL_UI_LIST, 0)),
    // TEMPLATE=1 (Template B: SM-TL, Slice-Major Continuous Two-Level)
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT),
        ASCENDC_TPL_UINT_SEL(TEMPLATE, ASCENDC_TPL_UI_LIST, 1)),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT16),
        ASCENDC_TPL_UINT_SEL(TEMPLATE, ASCENDC_TPL_UI_LIST, 1)),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_BF16),
        ASCENDC_TPL_UINT_SEL(TEMPLATE, ASCENDC_TPL_UI_LIST, 1)),
    // TEMPLATE=2 (Template C: SM-CR, Slice-Major Cross-Core Reduction)
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT),
        ASCENDC_TPL_UINT_SEL(TEMPLATE, ASCENDC_TPL_UI_LIST, 2)),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT16),
        ASCENDC_TPL_UINT_SEL(TEMPLATE, ASCENDC_TPL_UI_LIST, 2)),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_BF16),
        ASCENDC_TPL_UINT_SEL(TEMPLATE, ASCENDC_TPL_UI_LIST, 2)),
    // TEMPLATE=3 (Template D: SM-ST, Slice-Major Stride)
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT),
        ASCENDC_TPL_UINT_SEL(TEMPLATE, ASCENDC_TPL_UI_LIST, 3)),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT16),
        ASCENDC_TPL_UINT_SEL(TEMPLATE, ASCENDC_TPL_UI_LIST, 3)),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_BF16),
        ASCENDC_TPL_UINT_SEL(TEMPLATE, ASCENDC_TPL_UI_LIST, 3)),
    // TEMPLATE=4 (Template E: BM-VD, Block-Major Vector Direct)
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT),
        ASCENDC_TPL_UINT_SEL(TEMPLATE, ASCENDC_TPL_UI_LIST, 4)),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT16),
        ASCENDC_TPL_UINT_SEL(TEMPLATE, ASCENDC_TPL_UI_LIST, 4)),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_BF16),
        ASCENDC_TPL_UINT_SEL(TEMPLATE, ASCENDC_TPL_UI_LIST, 4)),
    // TEMPLATE=5 (Template F: BM-VG, Block-Major Vector Grouped)
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT),
        ASCENDC_TPL_UINT_SEL(TEMPLATE, ASCENDC_TPL_UI_LIST, 5)),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT16),
        ASCENDC_TPL_UINT_SEL(TEMPLATE, ASCENDC_TPL_UI_LIST, 5)),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_BF16),
        ASCENDC_TPL_UINT_SEL(TEMPLATE, ASCENDC_TPL_UI_LIST, 5)),
);

#endif // __RENORM_TILING_KEY_H__
