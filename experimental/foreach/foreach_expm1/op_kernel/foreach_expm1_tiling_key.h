/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 */

/*!
 * \file foreach_expm1_tiling_key.h
 * \brief Tiling key definitions for ForeachExpm1 (HALF=1, FLOAT=2, BF16=4, INT16=5, INT8=7, UINT8=8)
 */

#ifndef __FOREACH_EXPM1_TILING_KEY_H__
#define __FOREACH_EXPM1_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(
    ForeachExpm1,
    ASCENDC_TPL_UI_DECL(1, ASCENDC_TPL_UI_LIST, 1, 2, 4, 5, 7, 8));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UI_SEL(ASCENDC_TPL_UI_LIST, 1, 2, 4, 5, 7, 8)));

#endif