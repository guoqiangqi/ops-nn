/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file fused_mul_apply_momentum_def.cpp
 * \brief FusedMulApplyMomentum operator definition
 *
 * Inputs : var, accum, lr, x1, momentum, x2 (Tensor)
 *          - var/accum/x1 share shape and dtype
 *          - lr/momentum/x2 are scalar tensors (shape (1,))
 * Outputs: var_out, accum_out (Tensor, same shape/dtype as var)
 * Attr   : use_nesterov (bool, default false)
 * Target : ascend950 (primary), ascend910b / ascend910_93 (declared)
 *
 * Note on attribute set:
 *   reg_op.h additionally lists `use_locking`, but it is a TF-side runtime
 *   hint with no effect on the math and unused by every CANN consumer of this
 *   op. We intentionally do not register it; the kernel signature stays
 *   minimal (matches sibling apply_* optimizer ops in this directory).
 */

#include "register/op_def_registry.h"

namespace ops {

class FusedMulApplyMomentum : public OpDef {
public:
    explicit FusedMulApplyMomentum(const char* name) : OpDef(name)
    {
        auto cfgInput = [this](const char* n) -> void {
            this->Input(n)
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
                .AutoContiguous();
        };
        auto cfgOutput = [this](const char* n) -> void {
            this->Output(n)
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
                .AutoContiguous();
        };

        cfgInput("var");
        cfgInput("accum");
        cfgInput("lr");
        cfgInput("x1");
        cfgInput("momentum");
        cfgInput("x2");

        cfgOutput("var_out");
        cfgOutput("accum_out");

        this->Attr("use_nesterov").AttrType(OPTIONAL).Bool(false);

        OpAICoreConfig aiCoreConfig;
        aiCoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "fused_mul_apply_momentum");
        this->AICore().AddConfig("ascend910b", aiCoreConfig);
        this->AICore().AddConfig("ascend910_93", aiCoreConfig);
        this->AICore().AddConfig("ascend950", aiCoreConfig);
    }
};

OP_ADD(FusedMulApplyMomentum);

}  // namespace ops
