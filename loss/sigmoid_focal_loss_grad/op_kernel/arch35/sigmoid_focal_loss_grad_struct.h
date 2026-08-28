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

#define SIGMOID_FOCAL_LOSS_GRAD_MODE_0 0
#define SIGMOID_FOCAL_LOSS_GRAD_MODE_1 1
#define SIGMOID_FOCAL_LOSS_GRAD_MODE_2 2
#define SIGMOID_FOCAL_LOSS_GRAD_MODE_3 3
#define SIGMOID_FOCAL_LOSS_GRAD_MODE_4 4
#define SIGMOID_FOCAL_LOSS_GRAD_MODE_5 5
#define SIGMOID_FOCAL_LOSS_GRAD_MODE_6 6
#define SIGMOID_FOCAL_LOSS_GRAD_MODE_7 7
#define SIGMOID_FOCAL_LOSS_GRAD_MODE_8 8
#define SIGMOID_FOCAL_LOSS_GRAD_MODE_9 9
#define SIGMOID_FOCAL_LOSS_GRAD_MODE_10 10
#define SIGMOID_FOCAL_LOSS_GRAD_MODE_11 11

ASCENDC_TPL_ARGS_DECL(SigmoidFocalLossGrad,
                      ASCENDC_TPL_UINT_DECL(MODE, 4, ASCENDC_TPL_UI_LIST, SIGMOID_FOCAL_LOSS_GRAD_MODE_0,
                                            SIGMOID_FOCAL_LOSS_GRAD_MODE_1, SIGMOID_FOCAL_LOSS_GRAD_MODE_2,
                                            SIGMOID_FOCAL_LOSS_GRAD_MODE_3, SIGMOID_FOCAL_LOSS_GRAD_MODE_4,
                                            SIGMOID_FOCAL_LOSS_GRAD_MODE_5, SIGMOID_FOCAL_LOSS_GRAD_MODE_6,
                                            SIGMOID_FOCAL_LOSS_GRAD_MODE_7, SIGMOID_FOCAL_LOSS_GRAD_MODE_8,
                                            SIGMOID_FOCAL_LOSS_GRAD_MODE_9, SIGMOID_FOCAL_LOSS_GRAD_MODE_10,
                                            SIGMOID_FOCAL_LOSS_GRAD_MODE_11));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(MODE, ASCENDC_TPL_UI_LIST, SIGMOID_FOCAL_LOSS_GRAD_MODE_0, SIGMOID_FOCAL_LOSS_GRAD_MODE_1,
                         SIGMOID_FOCAL_LOSS_GRAD_MODE_2, SIGMOID_FOCAL_LOSS_GRAD_MODE_3, SIGMOID_FOCAL_LOSS_GRAD_MODE_4,
                         SIGMOID_FOCAL_LOSS_GRAD_MODE_5, SIGMOID_FOCAL_LOSS_GRAD_MODE_6, SIGMOID_FOCAL_LOSS_GRAD_MODE_7,
                         SIGMOID_FOCAL_LOSS_GRAD_MODE_8, SIGMOID_FOCAL_LOSS_GRAD_MODE_9,
                         SIGMOID_FOCAL_LOSS_GRAD_MODE_10, SIGMOID_FOCAL_LOSS_GRAD_MODE_11)));
