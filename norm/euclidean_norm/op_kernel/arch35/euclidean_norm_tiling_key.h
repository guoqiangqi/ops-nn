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
 * \file euclidean_norm_tiling_key.h
 * \brief EuclideanNorm TilingKey 模板参数声明
 *
 * 按 reduce-normal-pattern-design.md §三：只有 1 个 bool —— isTailR。
 *   isTailR == 1 → 偶数轴 pattern（AR / ARAR / ARARAR / ARARARAR），UB 内是 AR（尾 R）
 *   isTailR == 0 → 奇数轴 pattern（ARA / ARARA / ARARARA / ARARARARA），UB 内是 RA（尾 A）
 *
 * dtype 走 DTYPE_X 编译期实例化（fp16 / bf16 / fp32 / int32 共 4 份），
 * 与 isTailR 的 2 份相乘 ⇒ 共 8 份 binary。
 */
#ifndef OPS_NORM_EUCLIDEAN_NORM_TILING_KEY_H_
#define OPS_NORM_EUCLIDEAN_NORM_TILING_KEY_H_

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(
    EuclideanNorm,
    ASCENDC_TPL_BOOL_DECL(isTailR, 0, 1)
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_BOOL_SEL(isTailR, 0, 1)
    )
);

#endif // OPS_NORM_EUCLIDEAN_NORM_TILING_KEY_H_
