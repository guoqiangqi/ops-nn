/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// gru_block_cell_package/op_kernel/arch35/gru_block_cell_struct.h
// =============================================================================
//
// ROLE: GruBlockCell 的 TilingKey 模板参数（TPL）声明（DESIGN.md §6，Task 22 起
//   由样例的 RANK {4,8} 双档重构为 fp32-only 单档 key=0）。
//
//   ASCENDC_TPL 体系：ASCENDC_TPL_ARGS_DECL 声明编译期模板参数，
//   ASCENDC_TPL_SEL 生成模板特化分发表——每个 TPL_SEL 组合各编译一份 kernel
//   binary，运行期按 tilingKey（host 侧 SetTilingKey / GET_TPL_TILING_KEY 编码）
//   选择。本算子 fp32 单 dtype（对齐 TF T: {float}，DESIGN §2.2 唯一组合），
//   全 fp32（操作数与累加均 fp32）→ dtype 单值 {0}，binary 数 = 1
//   （DESIGN §6「模板划分表」）。
//
//   shape 因素（H<16 小 N pad、非 32B 对齐等）全部走运行时 tiling 参数 +
//   kernel 内 pad/截断，不进 tilingKey（DESIGN §8）。
//
// CONTENTS:
//   - GRU_BLOCK_CELL_TPL_FP32 = 0  （dtype 模板参数唯一取值 = tilingKey）
//   - ASCENDC_TPL_ARGS_DECL(GruBlockCell, ASCENDC_TPL_UINT_DECL(dtype, ...))
//   - ASCENDC_TPL_SEL（单一特化 dtype=0）
//
// OPERATOR NAME VARIANTS:
//   PascalCase   : GruBlockCell   — ASCENDC_TPL_ARGS_DECL 首参
//   snake_case   : gru_block_cell  — 文件名
//   UPPER_SNAKE  : GRU_BLOCK_CELL  — 宏名前缀、header guard
//
// =============================================================================

#ifndef GRU_BLOCK_CELL_STRUCT_H_
#define GRU_BLOCK_CELL_STRUCT_H_

#include "ascendc/host_api/tiling/template_argument.h" // ASCENDC_TPL macros

// ---------------------------------------------------------------------------
// dtype 模板参数取值（DESIGN §6 TPL_SEL 组合表：tilingKey=0 ↔ fp32 唯一组合）
// ---------------------------------------------------------------------------
#define GRU_BLOCK_CELL_TPL_FP32 0

// ---------------------------------------------------------------------------
// ASCENDC_TPL_ARGS_DECL — 声明编译期模板参数
//   dtype：uint 模板参量，位宽 1，取值列表 {GRU_BLOCK_CELL_TPL_FP32}
//   （kernel 入口 template <uint32_t dtype> 由 TPL 实例化绑定为 0）
// ---------------------------------------------------------------------------
// fp32-only（对齐 TF T: {float}）：全 fp32（操作数与累加均 fp32）
ASCENDC_TPL_ARGS_DECL(GruBlockCell, ASCENDC_TPL_UINT_DECL(dtype, 1, ASCENDC_TPL_UI_LIST, GRU_BLOCK_CELL_TPL_FP32));

// ---------------------------------------------------------------------------
// ASCENDC_TPL_SEL — 模板特化选择器（单一特化：dtype=GRU_BLOCK_CELL_TPL_FP32，
// 生成 1 份 kernel binary；DESIGN §6 binary 数合计 = 1）
// ---------------------------------------------------------------------------
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(dtype, ASCENDC_TPL_UI_LIST, GRU_BLOCK_CELL_TPL_FP32)));

#endif
