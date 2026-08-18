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
 * \file chamfer_distance_tiling_key.h
 * \brief
 */
#ifndef CHAMFER_DISTANCE_TILING_KEY_H
#define CHAMFER_DISTANCE_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

// 本算子无属性, 唯一的模板维度是输入是否 float16
#define CHAMFER_DISTANCE_TPL_KEY_DECL() ASCENDC_TPL_UINT_DECL(xyzIsHalf, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_LIST, 0, 1)

#define CHAMFER_DISTANCE_TPL_KEY_SEL() ASCENDC_TPL_UINT_SEL(xyzIsHalf, ASCENDC_TPL_UI_LIST, 0, 1)

ASCENDC_TPL_ARGS_DECL(ChamferDistance, CHAMFER_DISTANCE_TPL_KEY_DECL());

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(CHAMFER_DISTANCE_TPL_KEY_SEL()));

#endif // CHAMFER_DISTANCE_TILING_KEY_H
