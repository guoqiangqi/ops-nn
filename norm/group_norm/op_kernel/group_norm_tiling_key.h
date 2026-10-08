/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_NN_NORM_GROUP_NORM_TILING_KEY_H_
#define OPS_NN_NORM_GROUP_NORM_TILING_KEY_H_

#include "ascendc/host_api/tiling/template_argument.h"

#define GROUP_NORM_SCH_SMALL_GROUP 0
#define GROUP_NORM_SCH_GENERAL 1
#define GROUP_NORM_SCH_FP32_COMPAT 2
#define GROUP_NORM_SCH_FP32_CPG4 3
#define GROUP_NORM_SCH_FP32_TILE_REDUCE 4
#define GROUP_NORM_SCH_FP32_INPLACE 5
#define GROUP_NORM_SCH_FP32_FAST_RAW 6
#define GROUP_NORM_SCH_FP32_SPLIT_COMPAT 7

ASCENDC_TPL_ARGS_DECL(GroupNorm,
                      ASCENDC_TPL_UINT_DECL(schMode, 3, ASCENDC_TPL_UI_LIST, GROUP_NORM_SCH_SMALL_GROUP,
                                            GROUP_NORM_SCH_GENERAL, GROUP_NORM_SCH_FP32_COMPAT,
                                            GROUP_NORM_SCH_FP32_CPG4, GROUP_NORM_SCH_FP32_TILE_REDUCE,
                                            GROUP_NORM_SCH_FP32_INPLACE, GROUP_NORM_SCH_FP32_FAST_RAW,
                                            GROUP_NORM_SCH_FP32_SPLIT_COMPAT), );

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
                                                          GROUP_NORM_SCH_SMALL_GROUP, GROUP_NORM_SCH_GENERAL,
                                                          GROUP_NORM_SCH_FP32_COMPAT, GROUP_NORM_SCH_FP32_CPG4,
                                                          GROUP_NORM_SCH_FP32_TILE_REDUCE,
                                                          GROUP_NORM_SCH_FP32_INPLACE, GROUP_NORM_SCH_FP32_FAST_RAW,
                                                          GROUP_NORM_SCH_FP32_SPLIT_COMPAT)), );

#endif // OPS_NN_NORM_GROUP_NORM_TILING_KEY_H_
