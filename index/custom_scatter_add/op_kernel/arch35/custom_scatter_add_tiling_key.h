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
 * \file custom_scatter_add_tiling_key.h
 * \brief tiling key declare for custom_scatter_add
 *
 * 编码三个场景维度（禁止枚举 dtype，dtype 由 DTYPE_ 宏自动实例化）：
 *   - countMode：SortLib 计数类型（int32 安全与否）
 *   - shapeMode：index 与 src 形状关系（全等 / 前段子集）
 *   - keyDtype：linear_index/srcPos 的 key 类型（int16 / int32 / int64，按 max(var,src) 元素数）
 */

#ifndef CUSTOM_SCATTER_ADD_TILING_KEY_H
#define CUSTOM_SCATTER_ADD_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

#define SCATTER_ADD_COUNT_U32 0   // 计数类型 uint32_t（N <= 2^30）
#define SCATTER_ADD_COUNT_I64 1   // 计数类型 int64_t（N > 2^30）

#define SCATTER_ADD_SHAPE_SAME   0   // 所有 d: index.size(d) == src.size(d)
#define SCATTER_ADD_SHAPE_SUBSET 1   // 存在 d: index.size(d) < src.size(d)

#define SCATTER_ADD_KEY_I16 0   // key 类型 int16_t（max(var,src) <= 32767）
#define SCATTER_ADD_KEY_I32 1   // key 类型 int32_t（<= 2^31-1）
#define SCATTER_ADD_KEY_I64 2   // key 类型 int64_t（兜底）

ASCENDC_TPL_ARGS_DECL(
    CustomScatterAdd,
    ASCENDC_TPL_UINT_DECL(countMode, 1, ASCENDC_TPL_UI_LIST,
        SCATTER_ADD_COUNT_U32, SCATTER_ADD_COUNT_I64),
    ASCENDC_TPL_UINT_DECL(shapeMode, 1, ASCENDC_TPL_UI_LIST,
        SCATTER_ADD_SHAPE_SAME, SCATTER_ADD_SHAPE_SUBSET),
    ASCENDC_TPL_UINT_DECL(keyDtype, 2, ASCENDC_TPL_UI_LIST,
        SCATTER_ADD_KEY_I16, SCATTER_ADD_KEY_I32, SCATTER_ADD_KEY_I64)
);

#define SCATTER_ADD_TPL_ARGS_SEL(countVal, shapeVal, keyVal)                      \
    ASCENDC_TPL_ARGS_SEL(                                                          \
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),                         \
        ASCENDC_TPL_UINT_SEL(countMode, ASCENDC_TPL_UI_LIST, countVal),            \
        ASCENDC_TPL_UINT_SEL(shapeMode, ASCENDC_TPL_UI_LIST, shapeVal),            \
        ASCENDC_TPL_UINT_SEL(keyDtype, ASCENDC_TPL_UI_LIST, keyVal),               \
        ASCENDC_TPL_TILING_STRUCT_SEL(CustomScatterAddTilingData)                  \
    )

ASCENDC_TPL_SEL(
    SCATTER_ADD_TPL_ARGS_SEL(SCATTER_ADD_COUNT_U32, SCATTER_ADD_SHAPE_SAME,   SCATTER_ADD_KEY_I16),
    SCATTER_ADD_TPL_ARGS_SEL(SCATTER_ADD_COUNT_U32, SCATTER_ADD_SHAPE_SAME,   SCATTER_ADD_KEY_I32),
    SCATTER_ADD_TPL_ARGS_SEL(SCATTER_ADD_COUNT_U32, SCATTER_ADD_SHAPE_SAME,   SCATTER_ADD_KEY_I64),
    SCATTER_ADD_TPL_ARGS_SEL(SCATTER_ADD_COUNT_U32, SCATTER_ADD_SHAPE_SUBSET, SCATTER_ADD_KEY_I16),
    SCATTER_ADD_TPL_ARGS_SEL(SCATTER_ADD_COUNT_U32, SCATTER_ADD_SHAPE_SUBSET, SCATTER_ADD_KEY_I32),
    SCATTER_ADD_TPL_ARGS_SEL(SCATTER_ADD_COUNT_U32, SCATTER_ADD_SHAPE_SUBSET, SCATTER_ADD_KEY_I64),
    SCATTER_ADD_TPL_ARGS_SEL(SCATTER_ADD_COUNT_I64, SCATTER_ADD_SHAPE_SAME,   SCATTER_ADD_KEY_I16),
    SCATTER_ADD_TPL_ARGS_SEL(SCATTER_ADD_COUNT_I64, SCATTER_ADD_SHAPE_SAME,   SCATTER_ADD_KEY_I32),
    SCATTER_ADD_TPL_ARGS_SEL(SCATTER_ADD_COUNT_I64, SCATTER_ADD_SHAPE_SAME,   SCATTER_ADD_KEY_I64),
    SCATTER_ADD_TPL_ARGS_SEL(SCATTER_ADD_COUNT_I64, SCATTER_ADD_SHAPE_SUBSET, SCATTER_ADD_KEY_I16),
    SCATTER_ADD_TPL_ARGS_SEL(SCATTER_ADD_COUNT_I64, SCATTER_ADD_SHAPE_SUBSET, SCATTER_ADD_KEY_I32),
    SCATTER_ADD_TPL_ARGS_SEL(SCATTER_ADD_COUNT_I64, SCATTER_ADD_SHAPE_SUBSET, SCATTER_ADD_KEY_I64)
);

#endif
