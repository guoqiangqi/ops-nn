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
 * \file lamb_apply_optimizer_assign_apt.cpp
 * \brief LambApplyOptimizerAssign 算子 Kernel 入口（broadcast 类，arch35 / Ascend 950PR）
 *
 * 算子语义（与 design/01-semantics.md §1 一致）：
 *   square_grad   = grad * grad
 *   next_v        = beta_2 * inputv + one_minus_beta_2 * square_grad        → v_out
 *   next_m        = beta_1 * inputm + one_minus_beta_1 * grad               → m_out
 *   beta1_corr    = 1 - exp(steps * log(beta_1))                            (S 类)
 *   beta2_corr    = 1 - exp(steps * log(beta_2))                            (S 类)
 *   nv_unbiased   = next_v / beta2_corr
 *   nm_unbiased   = next_m / beta1_corr
 *   m_div_term    = nm_unbiased / (sqrt(nv_unbiased) + epsilon)
 *   wd_scalar     = do_use_weight * weight_decay_rate                       (S 类)
 *   update        = m_div_term + wd_scalar * input_param                    → update
 *
 * 输入 12 路（顺序与 OpDef 一致）：
 *   grad, inputv, inputm, input_param,
 *   beta_1, beta_2, one_minus_beta_1, one_minus_beta_2,
 *   epsilon, steps, do_use_weight, weight_decay_rate
 * 输出 3 路：
 *   update, v_out, m_out
 *
 * RANK 来自 TilingKey（孔径 8bit，取值 {4, 8} 两档）；
 * DTYPE_GRAD 由 CANN 框架按 OpDef Input(0)="grad" 注册类型注入（{DT_FLOAT, DT_FLOAT16}）。
 * （trap-019：Input(0)=grad → 使用 DTYPE_GRAD 而非 DTYPE_X0）
 *
 * developer-addenda §H8 强制：REGISTER_NONE_TILING + KERNEL_TASK_TYPE_DEFAULT(AIV_ONLY)
 *  - REGISTER_NONE_TILING：允许多个 GET_TILING_DATA_WITH_STRUCT（不同 RANK 走不同
 *    模板分档），broadcast 类必选；REGISTER_TILING_DEFAULT 在多次调用时会触发 EB0500
 *  - KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)：纯 Vector 算子，不走 Cube
 *
 * developer-addenda §H13 禁魔数：
 *  - kMaxInputSlots / kMaxOutputSlots 来自 op_kernel/arch35/lamb_apply_optimizer_assign_tiling_struct.h
 *    （间接 include；trap-007 单点真值）
 *
 * developer-addenda trap-013：
 *  - using LambApplyOptimizerAssignTilingDataN = ... 别名（避免宏内 <> 解析陷阱）
 *  - 跨地址空间 cast 仅在 SetGlobalBuffer 标准模式下豁免（由 kernel.h Init 内部处理）
 */
#include "kernel_operator.h"
#include "arch35/lamb_apply_optimizer_assign_tiling_struct.h"
#include "arch35/lamb_apply_optimizer_assign_kernel.h"
#include "arch35/lamb_apply_optimizer_assign_struct.h"

// ============================================================
// 模板别名（trap-013：宏内 <> 解析陷阱规避）
// ============================================================
using LambApplyOptimizerAssignTilingDataR4 = LambApplyOptimizerAssignTilingData<4>;
using LambApplyOptimizerAssignTilingDataR8 = LambApplyOptimizerAssignTilingData<8>;

// ============================================================
// 算子核函数入口（global 标记由 CANN 编译器注入，模板参数 RANK 来自 TilingKey）
//
// 输入参数顺序（与 OpDef 注册顺序严格一致）：
//   grad / inputv / inputm / input_param (4 主张量)
//   beta_1 / beta_2 / one_minus_beta_1 / one_minus_beta_2 (4 scalar)
//   epsilon / steps / do_use_weight / weight_decay_rate (4 scalar)
//   → 共 12 路 input
//   update / v_out / m_out → 共 3 路 output
//   workspace, tiling → 固定尾部
// ============================================================
template <int RANK>
__global__ __aicore__ void lamb_apply_optimizer_assign(
    GM_ADDR grad, GM_ADDR inputv, GM_ADDR inputm, GM_ADDR input_param,
    GM_ADDR beta_1, GM_ADDR beta_2,
    GM_ADDR one_minus_beta_1, GM_ADDR one_minus_beta_2,
    GM_ADDR epsilon, GM_ADDR steps,
    GM_ADDR do_use_weight, GM_ADDR weight_decay_rate,
    GM_ADDR update, GM_ADDR v_out, GM_ADDR m_out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    // 必须紧贴入口顶部：REGISTER_NONE_TILING（trap-013 / H8）
    REGISTER_NONE_TILING;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    // 入出参分组（kMaxInputSlots=12 / kMaxOutputSlots=3，H13 禁魔数）
    GM_ADDR ins[kMaxInputSlots] = {
        grad, inputv, inputm, input_param,
        beta_1, beta_2, one_minus_beta_1, one_minus_beta_2,
        epsilon, steps, do_use_weight, weight_decay_rate
    };
    GM_ADDR outs[kMaxOutputSlots] = { update, v_out, m_out };

    if constexpr (RANK == 4) {
        GET_TILING_DATA_WITH_STRUCT(LambApplyOptimizerAssignTilingDataR4, td, tiling);
        LambApplyOptimizerAssignKernel<DTYPE_GRAD, 4> kernel;
        kernel.Init(ins, outs, &td);
        kernel.Process();
    } else {
        // RANK == 8（两档全开；编译期 if constexpr 展开各自 kernel binary）
        GET_TILING_DATA_WITH_STRUCT(LambApplyOptimizerAssignTilingDataR8, td, tiling);
        LambApplyOptimizerAssignKernel<DTYPE_GRAD, 8> kernel;
        kernel.Init(ins, outs, &td);
        kernel.Process();
    }
}
