/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#ifndef MAX_POOL3D_TILING_KEY_H
#define MAX_POOL3D_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

#define MAX_POOL3D_SCH_MODE_FLOAT 0
#define MAX_POOL3D_SCH_MODE_FLOAT16 1
#define MAX_POOL3D_SCH_MODE_BF16 2

ASCENDC_TPL_ARGS_DECL(MaxPool3d,
    ASCENDC_TPL_UINT_DECL(schMode, 2, ASCENDC_TPL_UI_LIST,
        MAX_POOL3D_SCH_MODE_FLOAT,
        MAX_POOL3D_SCH_MODE_FLOAT16,
        MAX_POOL3D_SCH_MODE_BF16));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
        MAX_POOL3D_SCH_MODE_FLOAT,
        MAX_POOL3D_SCH_MODE_FLOAT16,
        MAX_POOL3D_SCH_MODE_BF16)));

#endif  // MAX_POOL3D_TILING_KEY_H
