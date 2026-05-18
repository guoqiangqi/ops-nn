/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhou Jianhua <@LePenseur>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file max_pooling_grad_tiling_key.h
 * \brief max_pooling_grad tiling key declare
 */

#ifndef MAX_POOLING_GRAD_TILING_KEY_H
#define MAX_POOLING_GRAD_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

#define MAXPOOL_GRAD_TPL_SCH_MODE_FP16 0
#define MAXPOOL_GRAD_TPL_SCH_MODE_FP32 1

ASCENDC_TPL_ARGS_DECL(
    MaxPoolingGrad,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST,
        MAXPOOL_GRAD_TPL_SCH_MODE_FP16,
        MAXPOOL_GRAD_TPL_SCH_MODE_FP32));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
        MAXPOOL_GRAD_TPL_SCH_MODE_FP16,
        MAXPOOL_GRAD_TPL_SCH_MODE_FP32)));

#endif
