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
 * \file dynamic_dual_level_mx_quant_struct.h
 * \brief
 */

#ifndef _DYNAMIC_DUAL_LEVEL_MX_QUANT_STRUCT_H_
#define _DYNAMIC_DUAL_LEVEL_MX_QUANT_STRUCT_H_

#include "ascendc/host_api/tiling/template_argument.h"

#define TPL_RINT 4
#define TPL_ROUND 0
#define TPL_FLOOR 1

#define TPL_DEFAULT 0
#define TPL_OPTIMIZE 1

#define TPL_DST_TYPE_FP4E2M1 40
#define TPL_DST_TYPE_FP4E1M2 41

#define TPL_SCALE_ALG_0 0
#define TPL_SCALE_ALG_2 2

namespace DynamicDualLevelMxQuantOp {
ASCENDC_TPL_ARGS_DECL(
    DynamicDualLevelMxQuant, ASCENDC_TPL_UINT_DECL(templateMode, 2, ASCENDC_TPL_UI_LIST, TPL_DEFAULT, TPL_OPTIMIZE),
    ASCENDC_TPL_UINT_DECL(roundMode, 3, ASCENDC_TPL_UI_LIST, TPL_RINT, TPL_ROUND, TPL_FLOOR),
    ASCENDC_TPL_UINT_DECL(dstType, 2, ASCENDC_TPL_UI_LIST, TPL_DST_TYPE_FP4E2M1, TPL_DST_TYPE_FP4E1M2),
    ASCENDC_TPL_UINT_DECL(scaleAlg, 2, ASCENDC_TPL_UI_LIST, TPL_SCALE_ALG_0, TPL_SCALE_ALG_2));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(templateMode, ASCENDC_TPL_UI_LIST, TPL_DEFAULT, TPL_OPTIMIZE),
    ASCENDC_TPL_UINT_SEL(roundMode, ASCENDC_TPL_UI_LIST, TPL_RINT, TPL_ROUND, TPL_FLOOR),
    ASCENDC_TPL_UINT_SEL(dstType, ASCENDC_TPL_UI_LIST, TPL_DST_TYPE_FP4E2M1, TPL_DST_TYPE_FP4E1M2),
    ASCENDC_TPL_UINT_SEL(scaleAlg, ASCENDC_TPL_UI_LIST, TPL_SCALE_ALG_0, TPL_SCALE_ALG_2)));

} // namespace DynamicDualLevelMxQuantOp

#endif // _DYNAMIC_DUAL_LEVEL_MX_QUANT_STRUCT_H_