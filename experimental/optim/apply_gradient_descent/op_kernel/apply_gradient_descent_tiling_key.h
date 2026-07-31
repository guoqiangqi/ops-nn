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
 * \file apply_gradient_descent_tiling_key.h
 * \brief apply_gradient_descent tiling key declare.
 *
 * The tiling key carries the schedule only. dtype is NOT part of it: the kernel takes the
 * element type from the framework-generated DTYPE_VAR macro (one binary per dtype, see
 * op_host/config/ascend910b/apply_gradient_descent_binary.json).
 *
 *   schMode = 0 (TILE_LOOP)   : per-core chunk spans several UB tiles -> double-buffered tile loop.
 *   schMode = 1 (SINGLE_TILE) : per-core chunk fits one UB tile -> one copy-in/compute/copy-out,
 *                               no loop and no second buffer (nothing to overlap with).
 */

#ifndef APPLY_GRADIENT_DESCENT_TILING_KEY_H
#define APPLY_GRADIENT_DESCENT_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

#define APPLY_GRADIENT_DESCENT_TPL_SCH_MODE_TILE_LOOP 0
#define APPLY_GRADIENT_DESCENT_TPL_SCH_MODE_SINGLE_TILE 1

ASCENDC_TPL_ARGS_DECL(ApplyGradientDescent, ASCENDC_TPL_UINT_DECL(schMode, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST,
                                                                  APPLY_GRADIENT_DESCENT_TPL_SCH_MODE_TILE_LOOP,
                                                                  APPLY_GRADIENT_DESCENT_TPL_SCH_MODE_SINGLE_TILE));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
                                                          APPLY_GRADIENT_DESCENT_TPL_SCH_MODE_TILE_LOOP,
                                                          APPLY_GRADIENT_DESCENT_TPL_SCH_MODE_SINGLE_TILE)));

#endif // APPLY_GRADIENT_DESCENT_TILING_KEY_H
