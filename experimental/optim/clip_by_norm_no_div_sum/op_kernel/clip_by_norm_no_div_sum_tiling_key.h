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
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file clip_by_norm_no_div_sum_tiling_key.h
 * \brief ClipByNormNoDivSum TilingKey template-argument declaration.
 *
 * Template parameters:
 *   - D_T_X:    Data type of x / greater_zeros / select_ones / maximum_ones / y.
 *               Supports {float32, float16} (authoritative op_proto
 *               REG_OP(ClipByNormNoDivSum): TensorType({DT_FLOAT16, DT_FLOAT})).
 *   - SCH_MODE: Schedule mode placeholder (only the default vectorised path is
 *               emitted in iteration-1; reserved for future Broadcast/Reduce
 *               specialisations).
 */
#ifndef __CLIP_BY_NORM_NO_DIV_SUM_TILING_KEY_H__
#define __CLIP_BY_NORM_NO_DIV_SUM_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define CLIP_BY_NORM_NO_DIV_SUM_SCH_MODE_DEFAULT 0

ASCENDC_TPL_ARGS_DECL(ClipByNormNoDivSum,
    ASCENDC_TPL_DATATYPE_DECL(D_T_X, C_DT_FLOAT, C_DT_FLOAT16, ASCENDC_TPL_INPUT(0)),
    ASCENDC_TPL_UINT_DECL(SCH_MODE, 8, ASCENDC_TPL_UI_LIST, CLIP_BY_NORM_NO_DIV_SUM_SCH_MODE_DEFAULT)
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT),
        ASCENDC_TPL_UINT_SEL(SCH_MODE, ASCENDC_TPL_UI_LIST, CLIP_BY_NORM_NO_DIV_SUM_SCH_MODE_DEFAULT)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT16),
        ASCENDC_TPL_UINT_SEL(SCH_MODE, ASCENDC_TPL_UI_LIST, CLIP_BY_NORM_NO_DIV_SUM_SCH_MODE_DEFAULT)
    )
);

#endif // __CLIP_BY_NORM_NO_DIV_SUM_TILING_KEY_H__
