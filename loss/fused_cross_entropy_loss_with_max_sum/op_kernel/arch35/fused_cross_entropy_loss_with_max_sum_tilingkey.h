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
 * \file fused_cross_entropy_loss_with_max_sum_tilingkey.h
 * \brief FusedCrossEntropyLossWithMaxSum TilingKey 模板参数声明（编译期派发，kernel 不感知 key 数值）
 */
#ifndef FUSED_CROSS_ENTROPY_LOSS_WITH_MAX_SUM_TILINGKEY_H
#define FUSED_CROSS_ENTROPY_LOSS_WITH_MAX_SUM_TILINGKEY_H

#include "ascendc/host_api/tiling/template_argument.h"

// 路径模式取值（完整路径 / 省显存路径），host 与 kernel 共用
#define FCE_TILING_PATH_FULL 0   // 完整路径：loss + softmax
#define FCE_TILING_PATH_MEMORY 1 // 省显存路径：仅 loss

namespace FusedCrossEntropyLossWithMaxSumKey {
ASCENDC_TPL_ARGS_DECL(FusedCrossEntropyLossWithMaxSum,
                      ASCENDC_TPL_UINT_DECL(PathMode, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST, FCE_TILING_PATH_FULL,
                                            FCE_TILING_PATH_MEMORY))

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(PathMode, ASCENDC_TPL_UI_LIST, FCE_TILING_PATH_FULL)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(PathMode, ASCENDC_TPL_UI_LIST, FCE_TILING_PATH_MEMORY)));
} // namespace FusedCrossEntropyLossWithMaxSumKey

#endif // FUSED_CROSS_ENTROPY_LOSS_WITH_MAX_SUM_TILINGKEY_H
