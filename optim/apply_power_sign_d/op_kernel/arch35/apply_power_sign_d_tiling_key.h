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
 * \file apply_power_sign_tiling_key.h
 * \brief TilingKey definition for ApplyPowerSignD operator (arch35 / DAV_3510)
 *
 * Iteration 2: Single TilingKey with multi-dtype support (FP32 + FP16 + BF16)
 */

#ifndef __APPLY_POWER_SIGN_D_TILING_KEY_H__
#define __APPLY_POWER_SIGN_D_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

// Single TilingKey with multi-dtype: float32, float16, bfloat16
ASCENDC_TPL_ARGS_DECL(ApplyPowerSignD,
    ASCENDC_TPL_DATATYPE_DECL(D_T_X, C_DT_FLOAT, C_DT_FLOAT16, C_DT_BF16, ASCENDC_TPL_INPUT(0))
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT16)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_BF16)
    )
);

#endif // __APPLY_POWER_SIGN_D_TILING_KEY_H__
