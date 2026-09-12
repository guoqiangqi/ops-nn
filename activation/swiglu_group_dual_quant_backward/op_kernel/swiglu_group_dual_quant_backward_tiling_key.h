/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 */

#ifndef SWIGLU_GROUP_DUAL_QUANT_BACKWARD_TILING_KEY_H
#define SWIGLU_GROUP_DUAL_QUANT_BACKWARD_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

#define TPL_LEGACY_MODE 0
#define TPL_MX_MODE 1
#define TPL_NO_GROUP_INDEX 0
#define TPL_GROUP_INDEX 1
#define TPL_NO_WEIGHT 0
#define TPL_WEIGHT 1

namespace SwigluGroupDualQuantBackwardOp {
ASCENDC_TPL_ARGS_DECL(
    SwigluGroupDualQuantBackward,
    ASCENDC_TPL_UINT_DECL(quantMode, 1, ASCENDC_TPL_UI_LIST, TPL_LEGACY_MODE, TPL_MX_MODE),
    ASCENDC_TPL_UINT_DECL(isGroupIdx, 1, ASCENDC_TPL_UI_LIST, TPL_NO_GROUP_INDEX, TPL_GROUP_INDEX),
    ASCENDC_TPL_UINT_DECL(isWeight, 1, ASCENDC_TPL_UI_LIST, TPL_NO_WEIGHT, TPL_WEIGHT));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(quantMode, ASCENDC_TPL_UI_LIST, TPL_LEGACY_MODE),
        ASCENDC_TPL_UINT_SEL(isGroupIdx, ASCENDC_TPL_UI_LIST, TPL_NO_GROUP_INDEX),
        ASCENDC_TPL_UINT_SEL(isWeight, ASCENDC_TPL_UI_LIST, TPL_NO_WEIGHT)),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(quantMode, ASCENDC_TPL_UI_LIST, TPL_MX_MODE),
        ASCENDC_TPL_UINT_SEL(isGroupIdx, ASCENDC_TPL_UI_LIST, TPL_NO_GROUP_INDEX, TPL_GROUP_INDEX),
        ASCENDC_TPL_UINT_SEL(isWeight, ASCENDC_TPL_UI_LIST, TPL_NO_WEIGHT, TPL_WEIGHT)));
} // namespace SwigluGroupDualQuantBackwardOp

#endif // SWIGLU_GROUP_DUAL_QUANT_BACKWARD_TILING_KEY_H
