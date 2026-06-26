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
 * \file apply_adagrad_dad_tiling_key.h
 * \brief TilingKey template parameter definitions for ApplyAdagradDAD (arch35)
 *
 * TilingKey mapping (based on var dtype):
 *   Key 0: float32  -> native fp32 compute path
 *   Key 1: float16  -> fp16->fp32->fp16 precision path
 *   Key 2: bfloat16 -> bf16->fp32->bf16 precision path
 *
 * Uses ASCENDC_TPL_SEL_PARAM template programming (TILING_KEY_IS macro is forbidden).
 */

#ifndef APPLY_ADAGRAD_DAD_TILING_KEY_H
#define APPLY_ADAGRAD_DAD_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

// CPU UT (`__CCE_KT_TEST__`) 走 ICPU_RUN_KF 路径, 直接以非模板 extern "C"
// 入口编译, 不参与 host tiling key 注册; 而 C_DT_FLOAT / ASCENDC_TPL_* 这
// 套宏在 UT 仅依赖的 kernel 头集合里没有定义, 因此在 UT 编译期屏蔽掉这段
// 注册可避免 "C_DT_FLOAT was not declared" 之类的硬错。
#ifndef __CCE_KT_TEST__
ASCENDC_TPL_ARGS_DECL(ApplyAdagradDAD,
    ASCENDC_TPL_DATATYPE_DECL(D_T_VAR, C_DT_FLOAT, C_DT_FLOAT16, C_DT_BF16, ASCENDC_TPL_INPUT(0))
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_VAR, C_DT_FLOAT)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_VAR, C_DT_FLOAT16)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_VAR, C_DT_BF16)
    ),
);
#endif  // __CCE_KT_TEST__

#endif // APPLY_ADAGRAD_DAD_TILING_KEY_H
