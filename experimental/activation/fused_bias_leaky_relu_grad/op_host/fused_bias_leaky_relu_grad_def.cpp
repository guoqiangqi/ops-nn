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
 * \file fused_bias_leaky_relu_grad_def.cpp
 * \brief FusedBiasLeakyReluGrad operator definition
 *
 * Computes: x_grad = scale * y_grad * (features > 0 ? 1 : negative_slope)
 *
 * Schema mirrors the legacy CANN op definition (ops-info-legacy.json):
 *   inputs : y_grad (fp16/fp32), features (fp16/fp32)
 *   outputs: x_grad (same dtype as y_grad)
 *   attrs  : negative_slope (float, default 0.2),
 *            scale          (float, default sqrt(2) ~= 1.414213562373)
 *
 * Boundary convention (matches TBE legacy impl): features <= 0 takes the
 * negative_slope branch.
 */
#include "register/op_def_registry.h"

namespace ops {
class FusedBiasLeakyReluGrad : public OpDef {
public:
    explicit FusedBiasLeakyReluGrad(const char* name) : OpDef(name)
    {
        this->Input("y_grad")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("features")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("x_grad")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        this->Attr("negative_slope").AttrType(OPTIONAL).Float(0.2f);
        this->Attr("scale").AttrType(OPTIONAL).Float(1.414213562373f);

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "fused_bias_leaky_relu_grad");
        this->AICore().AddConfig("ascend950", aicoreConfig);
        this->AICore().AddConfig("ascend910b", aicoreConfig);
    }
};
OP_ADD(FusedBiasLeakyReluGrad);
} // namespace ops
