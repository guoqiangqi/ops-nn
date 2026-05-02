/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0
 */

/*!
 * \file masked_scatter_tiling_key.h
 * \brief masked_scatter tiling key declare
 */

#ifndef __MASKED_SCATTER_TILING_KEY_H__
#define __MASKED_SCATTER_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define MASKED_SCATTER_TPL_SCH_MODE_SCALAR 0
#define MASKED_SCATTER_TPL_SCH_MODE_TENSOR 1

ASCENDC_TPL_ARGS_DECL(
    MaskedScatter,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, MASKED_SCATTER_TPL_SCH_MODE_SCALAR, MASKED_SCATTER_TPL_SCH_MODE_TENSOR));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, MASKED_SCATTER_TPL_SCH_MODE_SCALAR, MASKED_SCATTER_TPL_SCH_MODE_TENSOR)));

#endif
