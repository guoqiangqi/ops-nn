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

/**
 * \file multilabel_margin_loss_def.cpp
 * \brief MultilabelMarginLoss operator definition - declares inputs, outputs, attributes, and chip configuration.
 *
 * Forward signature (matches PyTorch multilabel_margin_loss_forward semantics):
 *   inputs:  self  (fp32/fp16/bf16)  shape [N, C] or [C]
 *            target (int64)           shape [N, C] or [C], terminated by -1
 *   outputs: out      (same dtype as self)  scalar (mean/sum) or [N] (none)
 *            isTarget (int32)               shape [N, C] - per-class membership mask
 *   attr:    reduction (string)            "none" / "mean" / "sum"
 */
#include "register/op_def_registry.h"

namespace ops {
class MultilabelMarginLossV2 : public OpDef {
public:
    explicit MultilabelMarginLossV2(const char* name) : OpDef(name)
    {
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("target")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("is_target")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Attr("reduction")
            .String("mean");

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "multilabel_margin_loss_v2");
        // Ascend950-only registration: legacy ASCEND910B/A3 still use the system-shipped
        // MultilabelMarginLoss kernel (int32 target / fp32 self pre-cast by aclnn). Our
        // experimental kernel runs natively on int64 target and bf16 self, which would
        // collide with the legacy aclnn cast chain if registered for ascend910b.
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};
OP_ADD(MultilabelMarginLossV2);
} // namespace ops
