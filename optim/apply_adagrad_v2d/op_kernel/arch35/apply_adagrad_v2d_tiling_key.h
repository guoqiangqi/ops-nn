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
 * \file apply_adagrad_v2d_tiling_key.h
 * \brief TilingKey 模板参数定义（ASCENDC_TPL_ARGS_DECL 方式）
 *
 * 迭代三：FP32 直算 + FP16/BF16 升精度分支（全 dtype）。
 * 迭代三修复：添加 UPDATE_SLOTS bool 参数，解决框架 TilingData 缓存复用问题。
 * lr 缓存碰撞修复：添加 LR_ZERO bool 参数，将 lr==0 编码到 TilingKey，
 *   使框架为 lr==0 和 lr!=0 维护独立的 TilingData 缓存条目。
 *
 * 模板参数：
 *   - D_T_X: 数据类型（float / float16 / bfloat16）
 *   - UPDATE_SLOTS: 是否更新 accum（bool, 0=false / 1=true）
 *   - LR_ZERO: 学习率是否为零（bool, 0=lr!=0 / 1=lr==0）
 *
 * TilingKey 编码（10 bits = 8 bits dtype + 1 bit updateSlots + 1 bit lrZero）：
 *   D_T_X 占低 8 位，UPDATE_SLOTS 占第 9 位，LR_ZERO 占第 10 位。
 *   不同 (dtype, updateSlots, lrZero) 组合产生不同的 TilingKey 值，
 *   使框架为每种组合维护独立的 TilingData 缓存条目。
 *
 * TilingKey 选择策略（ASCENDC_TPL_SEL）：
 *   3 dtypes × 2 updateSlots × 2 lrZero = 12 个 Kernel 二进制
 *   - (C_DT_FLOAT,  true/false, true/false)  → FP32 直算路径
 *   - (C_DT_FLOAT16, true/false, true/false) → FP16 升精度路径
 *   - (C_DT_BF16,   true/false, true/false) → BF16 升精度路径
 *
 * 禁止使用 TILING_KEY_IS 宏。
 */

#ifndef __APPLY_ADAGRAD_V2D_TILING_KEY_H__
#define __APPLY_ADAGRAD_V2D_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

// 迭代三修复：添加 UPDATE_SLOTS bool 参数（防缓存复用，issue_20260618）
// lr 缓存碰撞修复：添加 LR_ZERO bool 参数（将 lr==0 编码到 TilingKey）
// 参考 reduce_tiling_key_decl.h 中 ASCENDC_TPL_BOOL_DECL 的用法
ASCENDC_TPL_ARGS_DECL(ApplyAdagradV2D,
    ASCENDC_TPL_DATATYPE_DECL(D_T_X, C_DT_FLOAT, C_DT_FLOAT16, C_DT_BF16, ASCENDC_TPL_INPUT(0)),
    ASCENDC_TPL_BOOL_DECL(UPDATE_SLOTS, 0, 1),
    ASCENDC_TPL_BOOL_DECL(LR_ZERO, 0, 1)
);

// 3 dtypes × 2 updateSlots × 2 lrZero = 12 个 TilingKey 组合
ASCENDC_TPL_SEL(
    // FP32 直算路径
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT),
        ASCENDC_TPL_BOOL_SEL(UPDATE_SLOTS, 1),
        ASCENDC_TPL_BOOL_SEL(LR_ZERO, 0)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT),
        ASCENDC_TPL_BOOL_SEL(UPDATE_SLOTS, 1),
        ASCENDC_TPL_BOOL_SEL(LR_ZERO, 1)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT),
        ASCENDC_TPL_BOOL_SEL(UPDATE_SLOTS, 0),
        ASCENDC_TPL_BOOL_SEL(LR_ZERO, 0)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT),
        ASCENDC_TPL_BOOL_SEL(UPDATE_SLOTS, 0),
        ASCENDC_TPL_BOOL_SEL(LR_ZERO, 1)
    ),
    // FP16 升精度路径
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT16),
        ASCENDC_TPL_BOOL_SEL(UPDATE_SLOTS, 1),
        ASCENDC_TPL_BOOL_SEL(LR_ZERO, 0)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT16),
        ASCENDC_TPL_BOOL_SEL(UPDATE_SLOTS, 1),
        ASCENDC_TPL_BOOL_SEL(LR_ZERO, 1)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT16),
        ASCENDC_TPL_BOOL_SEL(UPDATE_SLOTS, 0),
        ASCENDC_TPL_BOOL_SEL(LR_ZERO, 0)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT16),
        ASCENDC_TPL_BOOL_SEL(UPDATE_SLOTS, 0),
        ASCENDC_TPL_BOOL_SEL(LR_ZERO, 1)
    ),
    // BF16 升精度路径
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_BF16),
        ASCENDC_TPL_BOOL_SEL(UPDATE_SLOTS, 1),
        ASCENDC_TPL_BOOL_SEL(LR_ZERO, 0)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_BF16),
        ASCENDC_TPL_BOOL_SEL(UPDATE_SLOTS, 1),
        ASCENDC_TPL_BOOL_SEL(LR_ZERO, 1)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_BF16),
        ASCENDC_TPL_BOOL_SEL(UPDATE_SLOTS, 0),
        ASCENDC_TPL_BOOL_SEL(LR_ZERO, 0)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_BF16),
        ASCENDC_TPL_BOOL_SEL(UPDATE_SLOTS, 0),
        ASCENDC_TPL_BOOL_SEL(LR_ZERO, 1)
    ),
);

#endif // __APPLY_ADAGRAD_V2D_TILING_KEY_H__
