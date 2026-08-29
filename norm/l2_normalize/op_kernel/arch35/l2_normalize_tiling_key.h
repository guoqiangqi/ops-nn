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
 * \file l2_normalize_tiling_key.h
 * \brief L2Normalize Ascend 950 template argument declaration.
 */
#ifndef OPS_NORM_L2_NORMALIZE_TILING_KEY_H_
#define OPS_NORM_L2_NORMALIZE_TILING_KEY_H_

#include "ascendc/host_api/tiling/template_argument.h"

#define L2N_MODE_EMPTY 0
#define L2N_MODE_FULL_LOAD 1
#define L2N_MODE_SPLIT_D 2
#define L2N_MODE_STRIDED 3
#define L2N_MODE_ELEMENTWISE 4

ASCENDC_TPL_ARGS_DECL(L2Normalize, ASCENDC_TPL_UINT_DECL(schMode, ASCENDC_TPL_4_BW, ASCENDC_TPL_UI_LIST, L2N_MODE_EMPTY,
                                                         L2N_MODE_FULL_LOAD, L2N_MODE_SPLIT_D, L2N_MODE_STRIDED,
                                                         L2N_MODE_ELEMENTWISE));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, L2N_MODE_EMPTY,
                                                          L2N_MODE_FULL_LOAD, L2N_MODE_SPLIT_D, L2N_MODE_STRIDED,
                                                          L2N_MODE_ELEMENTWISE)));

#endif // OPS_NORM_L2_NORMALIZE_TILING_KEY_H_
