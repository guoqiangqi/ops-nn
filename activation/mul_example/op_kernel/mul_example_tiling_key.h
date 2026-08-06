/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */

/*!
 * \file mul_example_tiling_key.h
 * \brief MulExample 算子 TilingKey 声明
 */

#ifndef __MUL_EXAMPLE_TILING_KEY_H__
#define __MUL_EXAMPLE_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define MUL_EXAMPLE_TPL_DT_FLOAT 0
#define MUL_EXAMPLE_TPL_DT_INT32 3

ASCENDC_TPL_ARGS_DECL(MulExample,
                      ASCENDC_TPL_DATATYPE_DECL(D_T, MUL_EXAMPLE_TPL_DT_FLOAT,
                                                MUL_EXAMPLE_TPL_DT_INT32,
                                                ASCENDC_TPL_INPUT(0)));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_DATATYPE_SEL(D_T,
                                                  MUL_EXAMPLE_TPL_DT_FLOAT)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_DATATYPE_SEL(D_T,
                                                  MUL_EXAMPLE_TPL_DT_INT32)), );

#endif // __MUL_EXAMPLE_TILING_KEY_H__
