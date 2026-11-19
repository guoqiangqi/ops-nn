/**
 * Copyright (c) 2026 CANN Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "register/op_def_registry.h"

namespace ops {
class CrossEntropyLossGradV2 : public OpDef {
public:
    explicit CrossEntropyLossGradV2(const char* name) : OpDef(name)
    {
        const std::vector<ge::DataType> xType = {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT16,
                                                 ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT16};
        const std::vector<ge::DataType> targetType = {ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
                                                      ge::DT_INT64, ge::DT_INT64, ge::DT_INT64};
        const std::vector<ge::DataType> floatType(6, ge::DT_FLOAT);
        const std::vector<ge::Format> formats(6, ge::FORMAT_ND);
        this->Input("input")
            .ParamType(REQUIRED)
            .DataType(xType)
            .Format(formats)
            .UnknownShapeFormat(formats)
            .AutoContiguous();
        this->Input("target")
            .ParamType(REQUIRED)
            .DataType(targetType)
            .Format(formats)
            .UnknownShapeFormat(formats)
            .AutoContiguous();
        this->Input("grad_loss")
            .ParamType(REQUIRED)
            .DataType(floatType)
            .Format(formats)
            .UnknownShapeFormat(formats)
            .AutoContiguous();
        this->Input("lse")
            .ParamType(REQUIRED)
            .DataType(floatType)
            .Format(formats)
            .UnknownShapeFormat(formats)
            .AutoContiguous();
        this->Output("x_grad").ParamType(REQUIRED).DataType(xType).Format(formats).UnknownShapeFormat(formats);
        this->Attr("ignore_index").AttrType(OPTIONAL).Int(-100);
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicRankSupportFlag(true).DynamicShapeSupportFlag(true);
        this->AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(CrossEntropyLossGradV2);
} // namespace ops
