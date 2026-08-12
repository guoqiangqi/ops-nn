/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS FILE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file avg_pool1d_tiling_key.h
 * \brief tiling key declare for avg_pool1d — single default scene mode (MDE §3.2)
 *        dtype 不枚举，由 DTYPE_ 宏自动实例化
 */

#ifndef AVG_POOL1D_TILING_KEY_H
#define AVG_POOL1D_TILING_KEY_H

// 引入模板参数声明和选择的宏定义
#include "ascendc/host_api/tiling/template_argument.h"

// TilingKey（场景模式）定义。
// TilingKey 的作用：在编译时区分不同的执行场景，为每个场景生成独立的 kernel 实例。
// 本算子只有一个默认场景（无特殊分档），因此只有一个模式值 0。
//
// 重要原则：TilingKey 仅编码"场景模式"，不枚举 dtype。
// dtype 由 DTYPE_ 宏在编译时自动实例化（每种 dtype 生成一个 kernel 副本），
// 这样 TilingKey 的取值空间更小，编译产物更精简。
#define AVG_POOL1D_SCH_MODE_DEFAULT 0

// ASCENDC_TPL_ARGS_DECL: 声明 kernel 的模板参数（Template Arguments Declaration）。
// 告诉编译框架：avg_pool1d kernel 有一个模板参数 schMode（场景模式），
// 编译框架会根据此声明为每个 schMode 取值生成一个 kernel 实例。
//
// 参数解析：
//   - AvgPool1d: 算子名（与 REG_OP 注册名对应）
//   - ASCENDC_TPL_UINT_DECL(schMode, 1, ...):
//     · schMode: 模板参数名
//     · 1: 参数在模板参数列表中的位置索引
//     · ASCENDC_TPL_UI_LIST: 参数取值方式为"用户输入列表"（由 Tiling 时指定）
//     · AVG_POOL1D_SCH_MODE_DEFAULT: 默认取值（0）
ASCENDC_TPL_ARGS_DECL(
    AvgPool1d,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, AVG_POOL1D_SCH_MODE_DEFAULT));

// ASCENDC_TPL_SEL: 选择模板参数的具体取值组合（Template Selection）。
// 告诉编译框架：为以下参数组合各生成一个 kernel 实例。
// 编译框架会展开所有组合，每个组合对应一个独立的 kernel 二进制。
//
// 参数解析（三层嵌套）：
//   1. ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY):
//      - 指定 kernel 运行在 AI Vector 核（AIV）上，不使用 AI Cube 核（AIC）
//      - avg_pool1d 是向量类算子，只需 AIV
//   2. ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, AVG_POOL1D_SCH_MODE_DEFAULT):
//      - schMode 的取值列表为 [0]（仅默认场景），编译时生成 1 个 schMode 实例
//   3. ASCENDC_TPL_TILING_STRUCT_SEL(AvgPool1dTilingData):
//      - 指定 Tiling 数据结构为 AvgPool1dTilingData
//      - kernel 运行时从此结构体读取 Tiling 参数
//
// 最终编译产物数 = schMode 取值数 × dtype 组合数（由 DTYPE_ 宏自动展开）
// 本算子：1 个 schMode × 2 个 dtype（float16/float32）= 2 个 kernel 实例
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, AVG_POOL1D_SCH_MODE_DEFAULT),
        ASCENDC_TPL_TILING_STRUCT_SEL(AvgPool1dTilingData)));

#endif  // AVG_POOL1D_TILING_KEY_H
