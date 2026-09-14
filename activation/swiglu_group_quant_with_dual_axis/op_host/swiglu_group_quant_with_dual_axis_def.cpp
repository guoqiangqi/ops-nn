/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "register/op_def_registry.h"
#include <vector>

namespace ops {
class SwigluGroupQuantWithDualAxis : public OpDef {
public:
    explicit SwigluGroupQuantWithDualAxis(const char* name) : OpDef(name)
    {
        const std::vector<ge::DataType> xTypes{ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                               ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_BF16,    ge::DT_BF16,
                                               ge::DT_BF16,    ge::DT_BF16,    ge::DT_BF16,    ge::DT_BF16};
        const std::vector<ge::DataType> weightTypes{ge::DT_FLOAT16, ge::DT_BF16,    ge::DT_FLOAT,   ge::DT_FLOAT16,
                                                    ge::DT_BF16,    ge::DT_FLOAT,   ge::DT_FLOAT16, ge::DT_BF16,
                                                    ge::DT_FLOAT,   ge::DT_FLOAT16, ge::DT_BF16,    ge::DT_FLOAT};
        const std::vector<ge::DataType> indexTypes(xTypes.size(), ge::DT_INT64);
        const std::vector<ge::DataType> yTypes{ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E4M3FN,
                                               ge::DT_FLOAT8_E5M2,   ge::DT_FLOAT8_E5M2,   ge::DT_FLOAT8_E5M2,
                                               ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E4M3FN,
                                               ge::DT_FLOAT8_E5M2,   ge::DT_FLOAT8_E5M2,   ge::DT_FLOAT8_E5M2};
        const std::vector<ge::DataType> scaleTypes(xTypes.size(), ge::DT_FLOAT8_E8M0);
        const std::vector<ge::Format> formats(xTypes.size(), ge::FORMAT_ND);

        this->Input("x")
            .ParamType(REQUIRED)
            .DataType(xTypes)
            .Format(formats)
            .UnknownShapeFormat(formats)
            .AutoContiguous();
        this->Input("weight")
            .ParamType(OPTIONAL)
            .DataType(weightTypes)
            .Format(formats)
            .UnknownShapeFormat(formats)
            .AutoContiguous();
        this->Input("group_index")
            .ParamType(OPTIONAL)
            .DataType(indexTypes)
            .Format(formats)
            .UnknownShapeFormat(formats)
            .AutoContiguous();
        this->Output("y1").ParamType(REQUIRED).DataType(yTypes).Format(formats).UnknownShapeFormat(formats);
        this->Output("mx_scale1").ParamType(REQUIRED).DataType(scaleTypes).Format(formats).UnknownShapeFormat(formats);
        this->Output("y2").ParamType(REQUIRED).DataType(yTypes).Format(formats).UnknownShapeFormat(formats);
        this->Output("mx_scale2").ParamType(REQUIRED).DataType(scaleTypes).Format(formats).UnknownShapeFormat(formats);
        this->Output("y_origin").ParamType(REQUIRED).DataType(xTypes).Format(formats).UnknownShapeFormat(formats);

        this->Attr("dst_type").AttrType(OPTIONAL).Int(ge::DT_FLOAT8_E4M3FN);
        this->Attr("quant_mode").AttrType(OPTIONAL).Int(1);
        this->Attr("clamp_limit").AttrType(OPTIONAL).Float(-1.0f);
        this->Attr("output_origin").AttrType(OPTIONAL).Bool(false);
        this->Attr("alpha").AttrType(OPTIONAL).Float(1.0f);
        this->Attr("bias").AttrType(OPTIONAL).Float(0.0f);

        this->AICore().LaunchWithZeroEleOutputTensors(true);
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(false)
            .ExtendCfgInfo("opFile.value", "swiglu_group_quant_with_dual_axis")
            .ExtendCfgInfo("kernelSrc.value", "swiglu_group_quant_with_dual_axis")
            .ExtendCfgInfo("opInterface.value", "swiglu_group_quant_with_dual_axis");
        this->AICore().AddConfig("ascend950", config);
    }
};

OP_ADD(SwigluGroupQuantWithDualAxis);
} // namespace ops
