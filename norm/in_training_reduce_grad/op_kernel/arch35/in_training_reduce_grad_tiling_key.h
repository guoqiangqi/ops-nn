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
 * \file in_training_reduce_grad_tiling_key.h
 * \brief INTrainingReduceGrad 算子 TPL 模板参数声明（arch35 架构）
 *
 * 模板参数 RANK：编译时维度选择
 *   - RANK=4: 1-4D 张量
 *   - RANK=8: 5-8D 张量
 * 模板参数 EMPTY：空 tensor 识别
 *   - EMPTY=0: 非空输入，正常计算
 *   - EMPTY=1: 任一维为 0 的空输入，kernel 直接返回空输出
 * 通过 ASCENDC_TPL 宏声明模板参数，构建系统为每种组合生成独立 kernel 二进制
 */

#ifndef __IN_TRAINING_REDUCE_GRAD_TILING_KEY_H__
#define __IN_TRAINING_REDUCE_GRAD_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h" // ASCENDC_TPL macros

// ---------------------------------------------------------------------------
// Rank value constants for TPL template dispatch
//   These values correspond to the RANK template parameter.
//   RANK=4: tensors with 4 dimensions (uses TilingData4)
//   RANK=8: tensors with 5-8 dimensions (uses TilingData8)
// ---------------------------------------------------------------------------
#define IN_TRAINING_REDUCE_GRAD_RANK_4 4
#define IN_TRAINING_REDUCE_GRAD_RANK_8 8
#define IN_TRAINING_REDUCE_GRAD_NOT_EMPTY 0
#define IN_TRAINING_REDUCE_GRAD_EMPTY 1

// ---------------------------------------------------------------------------
// ASCENDC_TPL_ARGS_DECL — declares compile-time template arguments
//
// Arguments:
//   INTrainingReduceGrad  → operator type name (used as namespace/prefix for generated code)
//   ASCENDC_TPL_UINT_DECL(RANK, 8, ASCENDC_TPL_UI_LIST, IN_TRAINING_REDUCE_GRAD_RANK_4, IN_TRAINING_REDUCE_GRAD_RANK_8)
//     → declares a template parameter "RANK" of type uint
//     → bit width: 8
//     → list type: ASCENDC_TPL_UI_LIST (uint-list)
//     → allowed values: IN_TRAINING_REDUCE_GRAD_RANK_4 (4) and IN_TRAINING_REDUCE_GRAD_RANK_8 (8)
//   ASCENDC_TPL_UINT_DECL(EMPTY, 1, ASCENDC_TPL_UI_LIST, IN_TRAINING_REDUCE_GRAD_NOT_EMPTY,
//   IN_TRAINING_REDUCE_GRAD_EMPTY)
//     → declares a template parameter "EMPTY" of type uint
//     → bit width: 1
//     → list type: ASCENDC_TPL_UI_LIST (uint-list)
//     → allowed values: IN_TRAINING_REDUCE_GRAD_NOT_EMPTY (0) and IN_TRAINING_REDUCE_GRAD_EMPTY (1)
// ---------------------------------------------------------------------------
ASCENDC_TPL_ARGS_DECL(INTrainingReduceGrad,
                      ASCENDC_TPL_UINT_DECL(RANK, 8, ASCENDC_TPL_UI_LIST, IN_TRAINING_REDUCE_GRAD_RANK_4,
                                            IN_TRAINING_REDUCE_GRAD_RANK_8),
                      ASCENDC_TPL_UINT_DECL(EMPTY, 1, ASCENDC_TPL_UI_LIST, IN_TRAINING_REDUCE_GRAD_NOT_EMPTY,
                                            IN_TRAINING_REDUCE_GRAD_EMPTY));

// ---------------------------------------------------------------------------
// ASCENDC_TPL_SEL — generates template specialization selectors
//
// Each ASCENDC_TPL_ARGS_SEL line creates a specialization for one combination
// of template parameter values. The compiler will generate separate kernel
// binaries for each specialization.
//
// Line 1: (RANK=4, EMPTY=0) → normal path for 4-D tensors
// Line 2: (RANK=4, EMPTY=1) → empty tensor fast path (kernel returns directly)
// Line 3: (RANK=8, EMPTY=0) → normal path for 5-8D tensors
// ---------------------------------------------------------------------------
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(RANK, ASCENDC_TPL_UI_LIST, IN_TRAINING_REDUCE_GRAD_RANK_4),
                         ASCENDC_TPL_UINT_SEL(EMPTY, ASCENDC_TPL_UI_LIST, IN_TRAINING_REDUCE_GRAD_NOT_EMPTY)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(RANK, ASCENDC_TPL_UI_LIST, IN_TRAINING_REDUCE_GRAD_RANK_4),
                         ASCENDC_TPL_UINT_SEL(EMPTY, ASCENDC_TPL_UI_LIST, IN_TRAINING_REDUCE_GRAD_EMPTY)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(RANK, ASCENDC_TPL_UI_LIST, IN_TRAINING_REDUCE_GRAD_RANK_8),
                         ASCENDC_TPL_UINT_SEL(EMPTY, ASCENDC_TPL_UI_LIST, IN_TRAINING_REDUCE_GRAD_NOT_EMPTY)));

#endif // __IN_TRAINING_REDUCE_GRAD_TILING_KEY_H__
