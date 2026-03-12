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
 * \file hello_world_tiling_key.h
 * \brief hello_world tiling key declare
 */

#ifndef __HELLO_WORLD_TILING_KEY_H__
#define __HELLO_WORLD_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"


// This means - "Declate template arguments for op PpMatmulFp16Nz";
ASCENDC_TPL_ARGS_DECL(PpMatmulFp16Nz, // opName
    ASCENDC_TPL_UINT_DECL(SwizzleDirect, 1, ASCENDC_TPL_UI_LIST, 0, 1),
    ASCENDC_TPL_UINT_DECL(TA, 1, ASCENDC_TPL_UI_LIST, 0, 1),
    ASCENDC_TPL_UINT_DECL(TB, 1, ASCENDC_TPL_UI_LIST, 0, 1),
    ASCENDC_TPL_UINT_DECL(EnablePreload, 1, ASCENDC_TPL_UI_LIST, 0, 1)
    // template case(name, bit_size, list, allowed values)
);

// Which combination actually to compile
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(SwizzleDirect, ASCENDC_TPL_UI_LIST, 0, 1),
    ASCENDC_TPL_UINT_SEL(TA, ASCENDC_TPL_UI_LIST, 0, 1),
    ASCENDC_TPL_UINT_SEL(TB, ASCENDC_TPL_UI_LIST, 0, 1),
    ASCENDC_TPL_UINT_SEL(EnablePreload, ASCENDC_TPL_UI_LIST, 0, 1)
)
);

#endif
