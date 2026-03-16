/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file add_rms_norm_dynamic_mx_quant_def.cpp
 * \brief Operator definition with 12 dtype combinations (3 input x 4 output).
 *
 * Input dtypes:  bf16, fp16, fp32
 * Output dtypes: fp4_e2m1, fp4_e1m2, fp8_e4m3fn, fp8_e5m2
 * Scale dtype:   fp8_e8m0 (always)
 * Attrs:         epsilon (Float), dst_type (Int), quant_alg (Int), round_mode (String)
 */
#include "register/op_def_registry.h"

namespace ops {

// Input x1/x2/gamma dtype combinations: 12 entries (bf16 x4, fp16 x4, fp32 x4)
static const std::vector<ge::DataType> xDataType = {
    ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16,
    ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
    ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16,
    ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16
};

static const std::vector<ge::DataType> gammaBetaDataType = {
    ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16,
    ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
    ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
    ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT
};

// Output y dtype combinations: fp4_e2m1, fp4_e1m2, fp8_e4m3fn, fp8_e5m2 x3
static const std::vector<ge::DataType> yDataType = {
    static_cast<ge::DataType>(40),  // DT_FLOAT4_E2M1
    static_cast<ge::DataType>(41),  // DT_FLOAT4_E1M2
    ge::DT_FLOAT8_E4M3FN,
    ge::DT_FLOAT8_E5M2,
    static_cast<ge::DataType>(40),  // DT_FLOAT4_E2M1
    static_cast<ge::DataType>(41),  // DT_FLOAT4_E1M2
    ge::DT_FLOAT8_E4M3FN,
    ge::DT_FLOAT8_E5M2,
    static_cast<ge::DataType>(40),  // DT_FLOAT4_E2M1
    static_cast<ge::DataType>(41),  // DT_FLOAT4_E1M2
    ge::DT_FLOAT8_E4M3FN,
    ge::DT_FLOAT8_E5M2,
    static_cast<ge::DataType>(40),  // DT_FLOAT4_E2M1
    static_cast<ge::DataType>(41),  // DT_FLOAT4_E1M2
    ge::DT_FLOAT8_E4M3FN,
    ge::DT_FLOAT8_E5M2
};

// Output mxscale dtype: always float8_e8m0
static const std::vector<ge::DataType> mxscaleDataType = {
    ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0,
    ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0,
    ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0,
    ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0
};

// Output rstd dtype: always float32
static const std::vector<ge::DataType> rstdDataType = {
    ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
    ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
    ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
    ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT
};

// Format: all ND
static const std::vector<ge::Format> formatList = {
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND
};

class AddRmsNormDynamicMxQuant : public OpDef {
public:
    explicit AddRmsNormDynamicMxQuant(const char* name) : OpDef(name)
    {
        this->Input("x1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("x2")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("gamma")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("beta")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({static_cast<ge::DataType>(40), static_cast<ge::DataType>(40), static_cast<ge::DataType>(40)})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("mxscale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("rstd")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        this->Attr("epsilon").AttrType(OPTIONAL).Float(1e-6);
        this->Attr("dst_type").AttrType(OPTIONAL).Int(40);  // default: FP4_E2M1
        this->Attr("quant_alg").AttrType(OPTIONAL).Int(0);  // default: floor-log2
        this->Attr("round_mode").AttrType(OPTIONAL).String("rint");  // "rint", "floor", "round"

        OpAICoreConfig config950;
        config950.Input("x1")
            .ParamType(REQUIRED)
            .DataType(xDataType)
            .Format(formatList)
            .UnknownShapeFormat(formatList)
            .AutoContiguous();
        config950.Input("x2")
            .ParamType(REQUIRED)
            .DataType(xDataType)
            .Format(formatList)
            .UnknownShapeFormat(formatList)
            .AutoContiguous();
        config950.Input("gamma")
            .ParamType(REQUIRED)
            .DataType(gammaBetaDataType)
            .Format(formatList)
            .UnknownShapeFormat(formatList)
            .AutoContiguous();
        config950.Input("beta")
            .ParamType(OPTIONAL)
            .DataType(gammaBetaDataType)
            .Format(formatList)
            .UnknownShapeFormat(formatList)
            .AutoContiguous();
        config950.Output("y")
            .ParamType(REQUIRED)
            .DataType(yDataType)
            .Format(formatList)
            .UnknownShapeFormat(formatList);
        config950.Output("mxscale")
            .ParamType(REQUIRED)
            .DataType(mxscaleDataType)
            .Format(formatList)
            .UnknownShapeFormat(formatList);
        config950.Output("x")
            .ParamType(REQUIRED)
            .DataType(xDataType)
            .Format(formatList)
            .UnknownShapeFormat(formatList);
        config950.Output("rstd")
            .ParamType(OPTIONAL)
            .DataType(rstdDataType)
            .Format(formatList)
            .UnknownShapeFormat(formatList);
        config950.DynamicCompileStaticFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .ExtendCfgInfo("opFile.value", "add_rms_norm_dynamic_mx_quant_apt");
        this->AICore().AddConfig("ascend950", config950);
    }
};
OP_ADD(AddRmsNormDynamicMxQuant);
} // namespace ops
