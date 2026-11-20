/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file flceg_tiling_key.h
 * \brief fused_linear_cross_entropy_loss_grad A5 (arch35) TilingKey / 模板参数声明。
 *
 * TilingKey 基线 8 = mode(2) × input dtype(2) × maskedTarget dtype(2)，KEY = mode×4 + inDtype×2 + idxDtype
 * （DESIGN.md §3.2）。声明顺序决定位布局（FastEncodeTilingKeyDirect：先声明者占低位），故按
 * T_IDX → T_IN → MODE 声明，使编码与设计公式一致。
 * 模板分发仅用 ASCENDC_TPL_ARGS_DECL / ASCENDC_TPL_SEL（编译期 if constexpr），全文禁用废弃宏
 * TILING_KEY_IS / BEGIN_TILING_DATA_DEF。
 *
 * 迭代一：仅实例化主线组合 highPerf × fp16 × int64（KEY=0）；省显存模式（KEY=4~7）与
 * bf16/int32 组合随迭代二扩展（DESIGN.md §7 / PLAN.md 迭代划分）。
 */

#ifndef FLCEG_TILING_KEY_H
#define FLCEG_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

// 模板维度取值（KEY 编码经 UI_LIST 下标完成：idx 0/1 ↔ 二值）
#define FLCEG_MODE_HIGH_PERF 0
#define FLCEG_MODE_MEM_SAVE 1
#define FLCEG_T_IN_FP16 0
#define FLCEG_T_IN_BF16 1
#define FLCEG_T_IDX_INT64 0
#define FLCEG_T_IDX_INT32 1

// 声明顺序（低位在前）：T_IDX(bit0) → T_IN(bit1) → MODE(bit2)
// KEY = mode*4 + inDtype*2 + idxDtype，与 DESIGN.md §3.2 公式一致
#define FLCEG_TPL_KEY_DECL()                                                                     \
    ASCENDC_TPL_UINT_DECL(T_IDX, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST,                         \
        FLCEG_T_IDX_INT64, FLCEG_T_IDX_INT32),                                                   \
    ASCENDC_TPL_UINT_DECL(T_IN, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST,                          \
        FLCEG_T_IN_FP16, FLCEG_T_IN_BF16),                                                        \
    ASCENDC_TPL_UINT_DECL(MODE, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST,                          \
        FLCEG_MODE_HIGH_PERF, FLCEG_MODE_MEM_SAVE)

// 迭代一主线：仅 highPerf × fp16 × int64（KEY=0）
#define FLCEG_TPL_MAINLINE_KEY_SEL()                                                             \
    ASCENDC_TPL_UINT_SEL(T_IDX, ASCENDC_TPL_UI_LIST, FLCEG_T_IDX_INT64),                         \
    ASCENDC_TPL_UINT_SEL(T_IN, ASCENDC_TPL_UI_LIST, FLCEG_T_IN_FP16),                            \
    ASCENDC_TPL_UINT_SEL(MODE, ASCENDC_TPL_UI_LIST, FLCEG_MODE_HIGH_PERF)

ASCENDC_TPL_ARGS_DECL(FusedLinearCrossEntropyLossGrad, FLCEG_TPL_KEY_DECL());

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(FLCEG_TPL_MAINLINE_KEY_SEL()));

#endif  // FLCEG_TILING_KEY_H
