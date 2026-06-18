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
 * \file apply_adam_with_amsgrad_v2_tiling_key.h
 * \brief ApplyAdamWithAmsgradV2 TilingKey 模板参数声明（arch35 / DAV_3510）
 *
 * 迭代二：3 dtype（K_FP32 / K_FP16 / K_BF16）。
 * 选择走 ASCENDC_TPL_SEL_PARAM 按 DTYPE_X 索引分发，禁用 TILING_KEY_IS 宏。
 *
 * 编码：位 [0:7] DTYPE_X — DataType 在 DECL 列表索引（C_DT_FLOAT/C_DT_FLOAT16/C_DT_BF16）。
 */
#ifndef __APPLY_ADAM_WITH_AMSGRAD_V2_TILING_KEY_H__
#define __APPLY_ADAM_WITH_AMSGRAD_V2_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(ApplyAdamWithAmsgradV2,
    ASCENDC_TPL_DATATYPE_DECL(DTYPE_X, C_DT_FLOAT, C_DT_FLOAT16, C_DT_BF16, ASCENDC_TPL_INPUT(0))
);

ASCENDC_TPL_SEL(
    // K_FP32
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(DTYPE_X, C_DT_FLOAT)
    ),
    // K_FP16
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(DTYPE_X, C_DT_FLOAT16)
    ),
    // K_BF16
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(DTYPE_X, C_DT_BF16)
    ),
);

#endif // __APPLY_ADAM_WITH_AMSGRAD_V2_TILING_KEY_H__
