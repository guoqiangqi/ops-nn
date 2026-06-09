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
 * \file lamb_apply_optimizer_assign_def.cpp
 * \brief LambApplyOptimizerAssign 算子注册定义（broadcast 类，12-in / 3-out，仅 ascend950）
 *
 * 算子语义（与 design/01-semantics.md §1 对齐 + op_kernel/lamb_apply_optimizer_assign_apt.cpp 一致）：
 *   square_grad   = grad * grad
 *   next_v        = mul2_x * inputv + mul3_x * square_grad        → inputv (output1)
 *   next_m        = mul0_x * inputm + mul1_x * grad               → inputm (output2)
 *   beta1_corr    = 1 - exp(steps * log(mul0_x))
 *   beta2_corr    = 1 - exp(steps * log(mul2_x))
 *   nv_unbiased   = next_v / beta2_corr
 *   nm_unbiased   = next_m / beta1_corr
 *   m_div_term    = nm_unbiased / (sqrt(nv_unbiased) + add2_y)
 *   wd_scalar     = do_use_weight * weight_decay_rate
 *   update        = m_div_term + wd_scalar * input3                          → output0
 *
 * 输入 12 路（顺序与 apt.cpp / kernel.h Init() 严格一致；Input(0)="grad" → DTYPE_GRAD，trap-019）：
 *   grad, inputv, inputm, input3 (4 路 F 主张量)
 *   mul0_x, mul1_x, mul2_x, mul3_x (4 scalar)
 *   add2_y, steps, do_use_weight, weight_decay_rate (4 scalar)
 *
 * 输出 3 路（名称对齐内置原型 ops_proto_legacy.h，inputv/inputm 与同名 input in-place）：
 *   output0, inputv, inputm
 *
 * DataType（Phase 1 §1.1.4 冻结 — bf16 禁用，仅 {DT_FLOAT, DT_FLOAT16}）：
 *   12 input 同 dtype × 3 output 同 dtype ∈ {DT_FLOAT, DT_FLOAT16}
 *
 * OpAICoreConfig flag（developer-addenda §6 锁定）：
 *   - DynamicRankSupportFlag(true) + DynamicShapeSupportFlag(true)（硬约束，必同时 true）
 *   - DynamicCompileStaticFlag(true)
 *   - PrecisionReduceFlag(false)（UB 整链 fp32，路径 A 不允许降精度）
 *
 * AICore：仅 ascend950 / arch35（NDDMA + V200 限定）
 * ExtendCfgInfo("opFile.value", "lamb_apply_optimizer_assign_apt")
 *   —— 对应 op_kernel/lamb_apply_optimizer_assign_apt.cpp
 */
#include "register/op_def_registry.h"

namespace ops {

class LambApplyOptimizerAssign : public OpDef {
public:
    explicit LambApplyOptimizerAssign(const char* name) : OpDef(name)
    {
        // ---- 12 路 input（顺序与 apt.cpp / kernel.h Init() 严格一致，名称对齐内置原型）----
        // trap-019：Input(0) 名 = "grad" → apt.cpp 用 DTYPE_GRAD 别名
        this->Input("grad")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("inputv")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("inputm")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("input3")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("mul0_x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("mul1_x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("mul2_x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("mul3_x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("add2_y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("steps")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("do_use_weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("weight_decay_rate")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        // ---- 3 路 output（名称对齐内置原型；inputv/inputm 与同名 input in-place）----
        this->Output("output0")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("inputv")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("inputm")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        // ---- AICore config（ascend950 / arch35）----
        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(false)
            .ExtendCfgInfo("opFile.value", "lamb_apply_optimizer_assign_apt");
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};

OP_ADD(LambApplyOptimizerAssign);

}  // namespace ops
