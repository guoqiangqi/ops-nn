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
// in_training_update_v2_package/op_host/in_training_update_v2_def.cpp
// =============================================================================
//
// ROLE: Operator definition (OpDef) for INTrainingUpdateV2.
//   This file defines the operator's complete interface to the CANN AICore
//   compilation pipeline. It specifies:
//   - Input/output tensor names, dtypes, formats, and whether they are REQUIRED or OPTIONAL
//   - Operator attributes (axis, num_axes, scale_from_blob) with default values
//   - AICore configuration: dynamic shape/rank support, precision reduction, kernel file link
//
//   The OpDef class is used by op_build to generate stubs and by the tiling
//   infrastructure to understand the operator interface at compile time.
//
// CONTENTS:
//   - class INTrainingUpdateV2 : public OpDef — operator definition
//   - OP_ADD(INTrainingUpdateV2) — registration macro
//
// OPERATOR NAME VARIANTS:
//   PascalCase   : INTrainingUpdateV2   — class name, OP_ADD argument
//   snake_case   : in_training_update_v2  — filename
//   UPPER_SNAKE  : IN_TRAINING_UPDATE_V2  — (not directly used)
//
// NAME REPLACEMENT RULES (to create FooBar operator):
//   INTrainingUpdateV2 → FooBar                           (class name, OP_ADD)
//   in_training_update_v2_def → foo_bar_def                 (filename)
//   in_training_update_v2_apt → foo_bar_apt                 (kernel file reference)
//   ascend950 → appropriate compute unit for target hardware
//
// =============================================================================

#include "register/op_def_registry.h" // OpDef base class, OP_ADD macro

namespace ops {

// arch35 (Ascend950) OpDef. dtype columns follow spec.yaml dtype_policy.supported_combinations:
//   col 0: x=fp16, sum/square_sum/gamma/beta/mean/variance=fp32 -> y=fp16, batch_mean/batch_variance=fp32
//   col 1: x=fp32, all others fp32                              -> y=fp32, batch_mean/batch_variance=fp32
class INTrainingUpdateV2 : public OpDef {
public:
    explicit INTrainingUpdateV2(const char* name) : OpDef(name)
    {
        // —— Inputs：x / sum / square_sum 必选；gamma / beta / mean / variance 可选 ——
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("sum")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("square_sum")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("gamma")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("beta")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("mean")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("variance")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        // —— Outputs：y 跟随 x；batch_mean / batch_variance 恒 fp32（shape 跟随 sum） ——
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("batch_mean")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("batch_variance")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        // —— Attrs：与官方 IR 一致 ——
        this->Attr("momentum").AttrType(OPTIONAL).Float(0.1);
        this->Attr("epsilon").AttrType(OPTIONAL).Float(0.00001);

        // —— AICore 配置（Ascend950 / arch35） ——
        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "in_training_update_v2_apt");
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};
OP_ADD(INTrainingUpdateV2);
} // namespace ops
