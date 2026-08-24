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
 * \file apply_ftrl_tiling_key.h
 * \brief ApplyFtrl TilingKey template-argument declaration (arch35 / Ascend950).
 *
 * Single-datatype TilingKey (D_T_VAR only): one template-instantiation per
 * dtype, one binary each. Tail is handled uniformly by DataCopyPad, empty
 * tensor (N=0) is short-circuited in host/kernel, so neither consumes an extra
 * key -> TilingKey count = 1 dimension.
 *
 * Uses the ASCENDC_TPL_ARGS_DECL template-argument mechanism. The deprecated
 * TILING_KEY_IS / BEGIN_TILING_DATA_DEF macros are forbidden.
 */

#ifndef APPLY_FTRL_TILING_KEY_H
#define APPLY_FTRL_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

// CPU UT (__CCE_KT_TEST__) compiles the non-template extern "C" entry directly
// and does not register host tiling keys; the C_DT_* / ASCENDC_TPL_* macros are
// unavailable in that kernel-only include set, so the registration is masked.
#ifndef __CCE_KT_TEST__
ASCENDC_TPL_ARGS_DECL(ApplyFtrl,
                      ASCENDC_TPL_DATATYPE_DECL(D_T_VAR, C_DT_FLOAT, C_DT_FLOAT16, C_DT_BF16, ASCENDC_TPL_INPUT(0)));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_DATATYPE_SEL(D_T_VAR, C_DT_FLOAT)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_DATATYPE_SEL(D_T_VAR, C_DT_FLOAT16)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_DATATYPE_SEL(D_T_VAR, C_DT_BF16)), );
#endif // __CCE_KT_TEST__

#endif // APPLY_FTRL_TILING_KEY_H
