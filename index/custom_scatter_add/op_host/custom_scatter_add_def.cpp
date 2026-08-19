/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file custom_scatter_add_def.cpp
 * \brief operator definition for custom_scatter_add
 */
#include "register/op_def_registry.h"

namespace ops {

// 数据类型组合（SE §5.3）：
//   var/src/y 三者同类型 ∈ {float32, float16, int32, bfloat16}
//   index 独立选择 ∈ {int32, int64}
// 组合总数 = 4 数据 dtype × 2 索引 dtype = 8
static const std::vector<ge::DataType> kDataDtypes = {
    ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT32, ge::DT_BF16,
    ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT32, ge::DT_BF16
};

static const std::vector<ge::DataType> kIdxDtypes = {
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
    ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64
};

static const std::vector<ge::Format> kFormat = {
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND
};

class CustomScatterAdd : public OpDef {
public:
    explicit CustomScatterAdd(const char* name) : OpDef(name)
    {
        this->Input("var")
            .ParamType(REQUIRED)
            .DataType(kDataDtypes)
            .Format(kFormat)
            .UnknownShapeFormat(kFormat)
            .AutoContiguous();
        this->Input("index")
            .ParamType(REQUIRED)
            .DataType(kIdxDtypes)
            .Format(kFormat)
            .UnknownShapeFormat(kFormat)
            .AutoContiguous();
        this->Input("src")
            .ParamType(REQUIRED)
            .DataType(kDataDtypes)
            .Format(kFormat)
            .UnknownShapeFormat(kFormat)
            .AutoContiguous();
        this->Output("var")
            .ParamType(REQUIRED)
            .DataType(kDataDtypes)
            .Format(kFormat)
            .UnknownShapeFormat(kFormat)
            .AutoContiguous();

        this->Attr("dim")
            .AttrType(OPTIONAL)
            .Int(0);

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "custom_scatter_add_apt");
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};

OP_ADD(CustomScatterAdd);
}  // namespace ops
