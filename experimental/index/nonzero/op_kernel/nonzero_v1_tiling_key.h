/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
/*!
 * \file nonzero_v1_tiling_key.h
 * \brief NonZeroV1 tiling key declarations
 */

#ifndef __NONZERO_V1_TILING_KEY_H__
#define __NONZERO_V1_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define NONZERO_V1_SCH_MODE_0 0

ASCENDC_TPL_ARGS_DECL(
    NonzeroV1,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, NONZERO_V1_SCH_MODE_0));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, NONZERO_V1_SCH_MODE_0)));

#endif
