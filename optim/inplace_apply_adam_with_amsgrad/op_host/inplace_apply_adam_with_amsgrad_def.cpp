/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// inplace_apply_adam_with_amsgrad_package/op_host/inplace_apply_adam_with_amsgrad_def.cpp
// =============================================================================
//
// ROLE: Operator definition (OpDef) for InplaceApplyAdamWithAmsgrad.
//   This file defines the operator's complete interface to the CANN AICore
//   compilation pipeline, matching the prototype contract in
//   docs/InplaceApplyAdamWithAmsgrad/develop/proto.md §1 (OpDef):
//   - 11 REQUIRED inputs: var, m, v, vhat, beta1_power, beta2_power, lr,
//     beta1, beta2, epsilon, grad (each DT_FLOAT/DT_FLOAT16/DT_BF16, FORMAT_ND)
//   - 4 REQUIRED outputs: var, m, v, vhat (in-place aliases of the same-name
//     inputs; same dtype/format lists)
//   - 1 OPTIONAL attr: use_locking (Bool, default false)
//   - AICore config: dynamic compile static, dynamic rank/shape support,
//     precision reduce; tiling bound to optiling::TilingFuncInplaceApplyAdamWithAmsgrad
//     (proto.md's generic `optiling::TilingFunc` binding) on ascend950.
//
//   def-driven dtype design: the DataType lists
//   ({DT_FLOAT, DT_FLOAT16, DT_BF16}) drive kernel binary generation — one
//   kernel binary per dtype combination row of proto.md §2 (all-fp32 /
//   all-fp16 / all-BF16; the all-BF16 row was added by the 2026-08-08
//   customer requirement change, aligning with TF
//   ResourceApplyAdamWithAmsgrad's bfloat16 registration).
//
// CONTENTS:
//   - forward declarations of the inference/tiling functions bound below
//   - class InplaceApplyAdamWithAmsgrad : public OpDef — operator definition
//   - registration macro
//
// OPERATOR NAME VARIANTS:
//   PascalCase   : InplaceApplyAdamWithAmsgrad   — class name, registration argument
//   snake_case   : inplace_apply_adam_with_amsgrad  — filename
//   UPPER_SNAKE  : INPLACE_APPLY_ADAM_WITH_AMSGRAD  — (not directly used)
//
// =============================================================================

#include "register/op_def_registry.h" // OpDef base class, registration macro

namespace ops {

// ---------------------------------------------------------------------------
// class InplaceApplyAdamWithAmsgrad : public OpDef
//
// Operator definition class (proto.md §1). The constructor chain-calls
// methods to define inputs, outputs, and attributes using a builder pattern.
//
// dtype combination note (proto.md §2, def-driven dtype design):
//   every input/output declares the same dtype column list
//   {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}; column i of every
//   parameter forms dtype combination row i (row 1 = all-fp32,
//   row 2 = all-fp16, row 3 = all-BF16 — row 3 added by the 2026-08-08
//   customer requirement change). The compilation pipeline generates one
//   kernel binary per row.
// ---------------------------------------------------------------------------
class InplaceApplyAdamWithAmsgrad : public OpDef {
public:
    explicit InplaceApplyAdamWithAmsgrad(const char* name) : OpDef(name)
    {
        // --- Inputs (proto.md order): var, m, v, vhat, beta1_power,
        //     beta2_power, lr, beta1, beta2, epsilon, grad ---
        // var/m/v/vhat/grad share the state shape; beta1_power/beta2_power/
        // lr/beta1/beta2/epsilon are scalar hyper-params (rank-0 or [1]).
        this->Input("var")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("m")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("v")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("vhat")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("beta1_power")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("beta2_power")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("lr")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("beta1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("beta2")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("epsilon")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("grad")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        // --- Outputs (proto.md order): var, m, v, vhat ---
        // Each output is the in-place alias of the same-name input
        // (same shape/dtype/format).
        this->Output("var")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("m")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("v")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("vhat")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        // --- Attribute: use_locking (Bool, OPTIONAL, default false) ---
        // Placeholder attr aligned with TF ResourceApplyAdamWithAmsgrad
        // (accepted, no effect in this implementation).
        this->Attr("use_locking").AttrType(OPTIONAL).Bool(false);

        // --- AICore Configuration for Ascend 950 (proto.md §1) ---
        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "inplace_apply_adam_with_amsgrad");
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};

// Registration:
//   Registers the InplaceApplyAdamWithAmsgrad OpDef class with the CANN operator definition registry.
//   This makes the operator visible to op_build and the rest of the CANN toolchain.
OP_ADD(InplaceApplyAdamWithAmsgrad);
} // namespace ops
