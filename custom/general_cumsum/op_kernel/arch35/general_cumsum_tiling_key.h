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
 * \file general_cumsum_tiling_key.h
 * \brief tiling key declare for general_cumsum (scene-encoded)
 */
#ifndef GENERAL_CUMSUM_TILING_KEY_H
#define GENERAL_CUMSUM_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

/* Scene modes (R007: encode run-time branch as compile-time tiling key) */
#define SCH_MODE_INNERMOST  0
#define SCH_MODE_OUTER      1

/* Only 2 scene modes — dtype is handled by DTYPE_X (R004) */
ASCENDC_TPL_ARGS_DECL(
    GeneralCumsum,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST,
        SCH_MODE_INNERMOST, SCH_MODE_OUTER));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
        SCH_MODE_INNERMOST, SCH_MODE_OUTER)));

#endif
