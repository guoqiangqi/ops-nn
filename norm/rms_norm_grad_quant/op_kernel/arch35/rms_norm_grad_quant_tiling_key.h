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
 * \file rms_norm_grad_quant_tiling_key.h
 * \brief
 */

#ifndef RMS_NORM_GRAD_QUANT_TILING_KEY_H
#define RMS_NORM_GRAD_QUANT_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"
// RmsNormGrad tiling key
#define COMPUTE_MODE_DX_FULL_LOAD 0
#define COMPUTE_MODE_DX_SPLIT_D 1

#define COMPUTE_MODE_DGAMMA_FULL_LOAD 0
#define COMPUTE_MODE_DGAMMA_BIG_M 1
#define COMPUTE_MODE_DGAMMA_WITH_LARGE_ROWS 2

// Quant tiling Key
#define COMPUTE_MODE_WITH_SCALES_X 0
#define COMPUTE_MODE_WITHOUT_SCALES_X 1

#define COMPUTE_MODE_WITH_ZERO_POINT_X 0
#define COMPUTE_MODE_WITHOUT_ZERO_POINT_X 1

#define COMPUTE_MODE_DIV_MODE 0
#define COMPUTE_MODE_NOT_DIV_MODE 1