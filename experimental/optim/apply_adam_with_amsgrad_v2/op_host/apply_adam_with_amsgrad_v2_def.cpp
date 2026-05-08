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
 * \file apply_adam_with_amsgrad_v2_def.cpp
 * \brief ApplyAdamWithAmsgradV2 operator definition
 *
 * Inputs:  var, m, v, vhat, grad (Tensor)
 *          + beta1Power, beta2Power, lr, beta1, beta2, epsilon (Scalar via Attr)
 * Outputs: varOut, mOut, vOut, vhatOut (Tensor, inplace with var/m/v/vhat)
 * Target:  ascend950 (arch35)
 *
 * Schema deviation note:
 *   The canonical TF/REG_OP schema lists beta1_power/beta2_power/lr/beta1/beta2/
 *   epsilon as 1-element Tensor inputs.  Following the apply_adamax precedent,
 *   the L2 ACLNN API takes them as aclScalar and passes them through TilingData
 *   as Float Attrs - this avoids a runtime DataCopyPad+GetValue prologue in the
 *   Kernel and matches CANN aclnn ergonomics.  The use_locking attr (also in
 *   the TF schema) is dropped since lock-based serialization is not modeled
 *   here; inplace semantics are guaranteed at the L2 layer via ViewCopy.
 */
#include "register/op_def_registry.h"

namespace ops {

class ApplyAdamWithAmsgradV2 : public OpDef {
public:
    explicit ApplyAdamWithAmsgradV2(const char* name) : OpDef(name)
    {
        auto cfgInput = [this](const char* n) -> void {
            this->Input(n)
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND})
                .AutoContiguous();
        };
        auto cfgOutput = [this](const char* n) -> void {
            this->Output(n)
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND})
                .AutoContiguous();
        };

        // 5 Tensor inputs: var, m, v, vhat, grad
        cfgInput("var");
        cfgInput("m");
        cfgInput("v");
        cfgInput("vhat");
        cfgInput("grad");

        // 4 Tensor outputs: varOut, mOut, vOut, vhatOut (inplace)
        cfgOutput("varOut");
        cfgOutput("mOut");
        cfgOutput("vOut");
        cfgOutput("vhatOut");

        // Scalar attrs (6): beta1Power, beta2Power, lr, beta1, beta2, epsilon
        // Indices in Tiling attrs: beta1Power=0, beta2Power=1, lr=2,
        //                          beta1=3, beta2=4, epsilon=5
        this->Attr("beta1Power").AttrType(REQUIRED).Float();
        this->Attr("beta2Power").AttrType(REQUIRED).Float();
        this->Attr("lr").AttrType(REQUIRED).Float();
        this->Attr("beta1").AttrType(REQUIRED).Float();
        this->Attr("beta2").AttrType(REQUIRED).Float();
        this->Attr("epsilon").AttrType(REQUIRED).Float();

        // ascend950 (arch35) configuration
        OpAICoreConfig aiCoreConfig;
        aiCoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "apply_adam_with_amsgrad_v2");
        this->AICore().AddConfig("ascend950", aiCoreConfig);

        // ascend910b configuration (kept for real-device validation parity with the
        // standalone ApplyAdamWithAmsgradV2Custom prototype - same compute kernel).
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(ApplyAdamWithAmsgradV2);

} // namespace ops
