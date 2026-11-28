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

// DAV_9201/9202（Ascend960）AIC:AIV 为 1:1，MIX 模板核型映射为 AIC_1_1；
// 仅影响 device 侧 kernel 实例化核型，host 下发的 tilingKey 数值不变（3510-to-920x CV11 Pattern B）
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202))
#define CONFIDENCE_HEAD_MIX_AIC_TYPE ASCENDC_TPL_MIX_AIC_1_1
#else
#define CONFIDENCE_HEAD_MIX_AIC_TYPE ASCENDC_TPL_MIX_AIC_1_2
#endif

#include "ascendc/host_api/tiling/template_argument.h"

#define CONFIDENCE_HEAD_FUSED_NO_MARKOV 0
#define CONFIDENCE_HEAD_FUSED_WITH_MARKOV 1

ASCENDC_TPL_ARGS_DECL(ConfidenceHeadFused,
                      ASCENDC_TPL_UINT_DECL(TILING_KEY, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST,
                                            CONFIDENCE_HEAD_FUSED_NO_MARKOV, CONFIDENCE_HEAD_FUSED_WITH_MARKOV));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(CONFIDENCE_HEAD_MIX_AIC_TYPE),
                                     ASCENDC_TPL_UINT_SEL(TILING_KEY, ASCENDC_TPL_UI_LIST,
                                                          CONFIDENCE_HEAD_FUSED_NO_MARKOV,
                                                          CONFIDENCE_HEAD_FUSED_WITH_MARKOV),
                                     ASCENDC_TPL_TILING_STRUCT_SEL(ConfidenceHeadFusedTilingData)), );
