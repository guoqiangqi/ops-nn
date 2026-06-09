/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file lamb_apply_weight_assign_apt.cpp
 * \brief LambApplyWeightAssign 算子 Kernel 入口（broadcast 类，arch35 / Ascend 950PR）
 *
 * 算子语义（与 design/01-semantics.md §1 一致）：
 *   g_norm_plus = (g_norm == 0) ? g_norm + 1 : g_norm
 *   w_over_g    = w_norm / g_norm_plus
 *   inner_sel   = (g_norm > 0) ? w_over_g : 1.0
 *   ratio       = (w_norm > 0) ? inner_sel : 1.0
 *   update_with_lr        = update × inputlr
 *   ratio_update_with_lr  = ratio  × update_with_lr
 *   out_param             = input_param − ratio_update_with_lr
 *
 * 输入 5 路（顺序与 OpDef / 内置原型一致）：
 *   input0(w_norm), input1(g_norm), input2(inputlr), input3(update), input_param
 * 输出 1 路：
 *   input_param（与输入同名，in-place 语义）
 *
 * RANK 来自 TilingKey（孔径 8bit，取值 {4, 8} 两档）；
 * DTYPE_INPUT0 由 CANN 框架按 OpDef Input(0)="input0" 注册类型注入（{DT_FLOAT, DT_FLOAT16}）。
 * 命名规则（build/tbe/dynamic/lamb_apply_weight_assign_apt.py `input_names[idx].upper()`）：
 *   "input0" → "INPUT0" → 宏名 DTYPE_INPUT0。
 * （OpDef Input/Output 名已对齐内置原型 LambApplyWeightAssign）
 *
 * developer-addenda §H8 强制：REGISTER_NONE_TILING + KERNEL_TASK_TYPE_DEFAULT(AIV_ONLY)
 *  - REGISTER_NONE_TILING：允许多个 GET_TILING_DATA_WITH_STRUCT（不同 RANK 走不同
 *    模板分档），broadcast 类必选；REGISTER_TILING_DEFAULT 在多次调用时会触发 EB0500
 *  - KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)：纯 Vector 算子，不走 Cube
 *
 * developer-addenda §H13 禁魔数：
 *  - kMaxInputSlots / kMaxOutputSlots 来自 op_kernel/arch35/lamb_apply_weight_assign_tiling_struct.h
 *    （间接 include；trap-007 单点真值）
 *
 * developer-addenda trap-013：
 *  - using LambApplyWeightAssignTilingDataN = ... 别名（避免宏内 <> 解析陷阱）
 *  - 跨地址空间 cast 仅在 SetGlobalBuffer 标准模式下豁免（由 kernel.h Init 内部处理）
 */
#include "kernel_operator.h"
#include "arch35/lamb_apply_weight_assign_tiling_struct.h"
#include "arch35/lamb_apply_weight_assign_kernel.h"
#include "arch35/lamb_apply_weight_assign_struct.h"

// ============================================================
// 模板别名（trap-013：宏内 <> 解析陷阱规避）
// ============================================================
using LambApplyWeightAssignTilingDataR4 = LambApplyWeightAssignTilingData<4>;
using LambApplyWeightAssignTilingDataR8 = LambApplyWeightAssignTilingData<8>;

// ============================================================
// 算子核函数入口（global 标记由 CANN 编译器注入，模板参数 RANK 来自 TilingKey）
//
// 输入参数顺序（与 OpDef 注册顺序严格一致）：
//   input0 / input1 / input2 (3 路 scalar：w_norm / g_norm / inputlr)
//   input3 / input_param (2 路主张量：update / input_param)
//   → 共 5 路 input
//   input_param → 共 1 路 output（与输入同名，in-place）
//   workspace, tiling → 固定尾部
// ============================================================
template <int RANK>
__global__ __aicore__ void lamb_apply_weight_assign(
    GM_ADDR input0, GM_ADDR input1, GM_ADDR input2,
    GM_ADDR input3, GM_ADDR inputParam,
    GM_ADDR outParam,
    GM_ADDR workspace, GM_ADDR tiling)
{
    // 必须紧贴入口顶部：REGISTER_NONE_TILING（trap-013 / H8）
    REGISTER_NONE_TILING;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    // 入出参分组（kMaxInputSlots=5 / kMaxOutputSlots=1，H13 禁魔数）
    GM_ADDR ins[kMaxInputSlots] = {
        input0, input1, input2, input3, inputParam
    };
    GM_ADDR outs[kMaxOutputSlots] = { outParam };

    if constexpr (RANK == 4) {
        GET_TILING_DATA_WITH_STRUCT(LambApplyWeightAssignTilingDataR4, td, tiling);
        LambApplyWeightAssignKernel<DTYPE_INPUT0, 4> kernel;
        kernel.Init(ins, outs, &td);
        kernel.Process();
    } else {
        // RANK == 8（两档全开；编译期 if constexpr 展开各自 kernel binary）
        GET_TILING_DATA_WITH_STRUCT(LambApplyWeightAssignTilingDataR8, td, tiling);
        LambApplyWeightAssignKernel<DTYPE_INPUT0, 8> kernel;
        kernel.Init(ins, outs, &td);
        kernel.Process();
    }
}
