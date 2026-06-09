/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// LambApplyWeightAssign TilingKey 模板参数声明（RANK only；dtype 走模板特化）
// 位置：math/lamb_apply_weight_assign/op_kernel/arch35/lamb_apply_weight_assign_struct.h
// 类合约：broadcast — developer-addenda §H2 / §H12
//
// 设计原则（与 xlogy / lamb_apply_optimizer_assign 同套）：
//   1. TilingKey 只编码 RANK（数值型，bit-width=8，取值 {4, 8} 两档）
//   2. dtype 由 CANN 框架按 OpDef Input(0)="input0" 注册的 DataType 列表自动派发
//      （DTYPE_INPUT0 别名注入；命名规则：build/tbe/dynamic/*_apt.py 的
//       input_names[idx].upper() 把 "input0" → "INPUT0"，故宏名为 DTYPE_INPUT0。
//       本算子 OpDef Input/Output 名已对齐内置原型 LambApplyWeightAssign）
//      LambApplyWeightAssign OpDef 注册 {DT_FLOAT, DT_FLOAT16}（bf16 禁用 / §1.1 冻结）
//      由框架展开 2 × 2 = 4 份 kernel binary（RANK={4,8} × dtype={fp32,fp16}）
//   3. ASCENDC_TPL_UINT_DECL 与 ASCENDC_TPL_UINT_SEL 的 bit-width = 8（数值型）
//
// 严禁 TILING_KEY_IS 宏（已废弃，模板参数+if constexpr 才是合法路径）

#ifndef LAMB_APPLY_WEIGHT_ASSIGN_STRUCT_H_
#define LAMB_APPLY_WEIGHT_ASSIGN_STRUCT_H_

#include "ascendc/host_api/tiling/template_argument.h"

// 与 op_kernel/arch35/lamb_apply_weight_assign_tiling_struct.h 中宏一致
// （H13 / trap-007 单点真值）
#ifndef LAMB_APPLY_WEIGHT_ASSIGN_RANK_4
#define LAMB_APPLY_WEIGHT_ASSIGN_RANK_4 4
#endif
#ifndef LAMB_APPLY_WEIGHT_ASSIGN_RANK_8
#define LAMB_APPLY_WEIGHT_ASSIGN_RANK_8 8
#endif

// ============================================================
// TilingKey 模板参数：RANK ∈ {4, 8}
// ============================================================
ASCENDC_TPL_ARGS_DECL(LambApplyWeightAssign,
    ASCENDC_TPL_UINT_DECL(RANK, 8, ASCENDC_TPL_UI_LIST,
        LAMB_APPLY_WEIGHT_ASSIGN_RANK_4, LAMB_APPLY_WEIGHT_ASSIGN_RANK_8)
);

// ============================================================
// TilingKey 实例化：两档 RANK 全开（H2 阻塞项；2 个 TilingKey；
// dtype 走模板特化不入 key，框架自动展开 2 × 2 = 4 份 kernel binary）
// ============================================================
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(RANK, ASCENDC_TPL_UI_LIST,
        LAMB_APPLY_WEIGHT_ASSIGN_RANK_4)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(RANK, ASCENDC_TPL_UI_LIST,
        LAMB_APPLY_WEIGHT_ASSIGN_RANK_8))
);

#endif  // LAMB_APPLY_WEIGHT_ASSIGN_STRUCT_H_
