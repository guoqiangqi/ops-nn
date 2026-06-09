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
 * \file lamb_apply_weight_assign_def.cpp
 * \brief LambApplyWeightAssign 算子注册定义（broadcast 类，5-in / 1-out，仅 ascend950 / arch35）
 *
 * 算子语义（与 design/01-semantics.md §1 + apt.cpp 注释一致）：
 *   g_norm_plus = (g_norm == 0) ? g_norm + 1 : g_norm
 *   w_over_g    = w_norm / g_norm_plus
 *   inner_sel   = (g_norm > 0) ? w_over_g : 1.0
 *   ratio       = (w_norm > 0) ? inner_sel : 1.0
 *   update_with_lr        = update × inputlr
 *   ratio_update_with_lr  = ratio × update_with_lr
 *   out_param             = input_param − ratio_update_with_lr
 *
 * 输入 5 路（顺序与 apt.cpp kernel.h Init() 严格一致；Input(0)="input0" → DTYPE_W_NORM，trap-019）：
 *   input0(w_norm), input1(g_norm), input2(inputlr) (3 路 scalar)
 *   input3(update), input_param   (2 路 F 主张量)
 *
 * 输出 1 路（名称对齐内置原型 ops_proto_legacy.h，输出与输入同名 input_param，in-place 语义）：
 *   input_param
 *
 * DataType（Phase 1 §1.1.4 冻结 — bf16 禁用，仅 {DT_FLOAT, DT_FLOAT16}）：
 *   5 input 同 dtype × 1 output 同 dtype ∈ {DT_FLOAT, DT_FLOAT16}
 *
 * OpAICoreConfig flag（developer-addenda §6 锁定）：
 *   - DynamicRankSupportFlag(true) + DynamicShapeSupportFlag(true)（硬约束，必同时 true）
 *   - DynamicCompileStaticFlag(true)
 *   - PrecisionReduceFlag(false)（UB 整链 fp32，路径 A 不允许降精度）
 *
 * AICore：仅 ascend950 / arch35（NDDMA + V200 限定）
 * ExtendCfgInfo("opFile.value", "lamb_apply_weight_assign_apt")
 *   —— 对应 op_kernel/lamb_apply_weight_assign_apt.cpp
 *
 * 命名约束（与 op_kernel/arch35/lamb_apply_weight_assign_struct.h ASCENDC_TPL_ARGS_DECL 第一参 + apt.cpp 入口函数名一致）：
 *   - 算子注册类名 / IMPL_OP_OPTILING 注册名 / IMPL_OP_INFERSHAPE 注册名 = LambApplyWeightAssign
 *   - opFile.value = lamb_apply_weight_assign_apt
 *
 * 注：本文件文件末尾仅一处算子注册宏调用（不在注释中复用该宏字面量），
 *     避免 cmake/gen_ops_info.cmake:267 `grep` 无锚点字串匹配污染 op_type 推断，
 *     导致 binary makefile 出现 `missing separator` 错误。
 */
#include "register/op_def_registry.h"

namespace ops {

class LambApplyWeightAssign : public OpDef {
public:
    explicit LambApplyWeightAssign(const char* name) : OpDef(name)
    {
        // ---- 5 路 input（顺序与 apt.cpp / kernel.h Init() 严格一致，名称对齐内置原型）----
        // trap-019：Input(0) 名 = "input0" → apt.cpp 用 DTYPE_W_NORM 别名
        this->Input("input0")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("input1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("input2")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("input3")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("input_param")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        // ---- 1 路 output（名称对齐内置原型，与输入同名 input_param，in-place 语义）----
        this->Output("input_param")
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
            .ExtendCfgInfo("opFile.value", "lamb_apply_weight_assign_apt");
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};

OP_ADD(LambApplyWeightAssign);

}  // namespace ops
