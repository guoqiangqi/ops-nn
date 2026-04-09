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
 * \file masked_fill_range_def.cpp
 * \brief
 */
#include <cstdint>
#include "register/op_def_registry.h"
namespace {
    static const std::vector<ge::DataType> xDataType = {
        ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_INT32, ge::DT_INT8};
    static const std::vector<ge::DataType> startEndDataType = {
        ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32};
    static const std::vector<ge::Format> formatList = {
        ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};
}

namespace ops {
class MaskedFillRange : public OpDef {
public:
    explicit MaskedFillRange(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .AutoContiguous()
            .DataType(xDataType)
            .Format(formatList)
            .UnknownShapeFormat(formatList);
        this->Input("start")
            .ParamType(REQUIRED)
            .AutoContiguous()
            .DataType(startEndDataType)
            .Format(formatList)
            .UnknownShapeFormat(formatList);
        this->Input("end")
            .ParamType(REQUIRED)
            .AutoContiguous()
            .DataType(startEndDataType)
            .Format(formatList)
            .UnknownShapeFormat(formatList);
        this->Input("value")
            .ParamType(REQUIRED)
            .AutoContiguous()
            .DataType(xDataType)
            .Format(formatList)
            .UnknownShapeFormat(formatList);
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType(xDataType)
            .Format(formatList)
            .UnknownShapeFormat(formatList);
        this->Attr("axis").AttrType(OPTIONAL).Int(-1);

        OpAICoreConfig aicore_config;
        aicore_config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "masked_fill_range");
        this->AICore().AddConfig("ascend910b", aicore_config);
    }
};

OP_ADD(MaskedFillRange);
}  // namespace ops
