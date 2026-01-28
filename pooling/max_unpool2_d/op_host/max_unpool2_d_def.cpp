/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_unpool2_d_def.cpp
 * \brief
 */
#include "register/op_def_registry.h"

namespace {
static const std::vector<ge::Format> format = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                               ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                               ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                               ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};

static const std::initializer_list<ge::DataType> varType = {
    ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_UINT8, ge::DT_INT16, ge::DT_INT32, ge::DT_INT64, ge::DT_DOUBLE,
    ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_UINT8, ge::DT_INT16, ge::DT_INT32, ge::DT_INT64, ge::DT_DOUBLE};

static const std::vector<ge::DataType> indicesType = {
    ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32};
}



namespace ops {
class MaxUnpool2D : public OpDef
{
public:
    explicit MaxUnpool2D(const char* name) : OpDef(name)
    {
        this->Input("var")
            .ParamType(REQUIRED)
            .DataType(varType)
            .Format(format)
            .UnknownShapeFormat(format);
        this->Input("indices")
            .ParamType(REQUIRED)
            .DataType(indicesType)
            .Format(format)
            .UnknownShapeFormat(format);
        this->Input("updates")
            .ParamType(REQUIRED)
            .DataType(varType)
            .Format(format)
            .UnknownShapeFormat(format);
        this->Output("var")
            .ParamType(REQUIRED)
            .DataType(varType)
            .Format(format)
            .UnknownShapeFormat(format);
        this->Attr("axis").AttrType(OPTIONAL).Int(2);
        this->Attr("reduction").AttrType(OPTIONAL).String("none");

        OpAICoreConfig aiCoreConfig;
        aiCoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .ExtendCfgInfo("opFile.value", "max_unpool2_d_apt");
        this->AICore().AddConfig("ascend910_95", aiCoreConfig);
    }
};

OP_ADD(MaxUnpool2D);
}