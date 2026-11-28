/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "ascendc/host_api/tiling/template_argument.h"

#define FGM_SINGLE_STAGE 1
#define FGM_DOUBLE_STAGE 2
#define FGM_STREAM_WEIGHT 0
#define FGM_FULL_LOAD_WEIGHT 1

ASCENDC_TPL_ARGS_DECL(FusedGateMatmulSigmoidMul,
                      ASCENDC_TPL_UINT_DECL(CV_STAGES, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, FGM_SINGLE_STAGE,
                                            FGM_DOUBLE_STAGE),
                      ASCENDC_TPL_BOOL_DECL(FULL_LOAD_WEIGHT, FGM_STREAM_WEIGHT, FGM_FULL_LOAD_WEIGHT));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                     ASCENDC_TPL_UINT_SEL(CV_STAGES, ASCENDC_TPL_UI_LIST, FGM_SINGLE_STAGE,
                                                          FGM_DOUBLE_STAGE),
                                     ASCENDC_TPL_BOOL_SEL(FULL_LOAD_WEIGHT, FGM_STREAM_WEIGHT, FGM_FULL_LOAD_WEIGHT),
                                     ASCENDC_TPL_TILING_STRUCT_SEL(FusedGateMatmulSigmoidMulTilingData)));
