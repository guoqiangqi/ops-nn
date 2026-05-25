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
 * \file general_topk_def.cpp
 * \brief op definition for general_topk
 */
#include "register/op_def_registry.h"

namespace ops {
static const std::vector<ge::DataType> kDataTypeValues = {
    ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16,
    ge::DT_INT32, ge::DT_INT16, ge::DT_INT64,
    ge::DT_INT8, ge::DT_UINT8
};

static const std::vector<ge::DataType> kDataTypeIndices = {
    ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
    ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
    ge::DT_INT64, ge::DT_INT64
};

static const std::vector<ge::Format> kFormat = {
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND
};
}  // namespace ops

namespace ops {
class GeneralTopk : public OpDef {
public:
    explicit GeneralTopk(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType(kDataTypeValues)
            .Format(kFormat)
            .UnknownShapeFormat(kFormat)
            .AutoContiguous();
        this->Output("values")
            .ParamType(REQUIRED)
            .DataType(kDataTypeValues)
            .Format(kFormat)
            .UnknownShapeFormat(kFormat)
            .AutoContiguous();
        this->Output("indices")
            .ParamType(REQUIRED)
            .DataType(kDataTypeIndices)
            .Format(kFormat)
            .UnknownShapeFormat(kFormat)
            .AutoContiguous();

        this->Attr("k")
            .AttrType(REQUIRED)
            .Int();
        this->Attr("dim")
            .AttrType(OPTIONAL)
            .Int(-1);
        this->Attr("largest")
            .AttrType(OPTIONAL)
            .Bool(true);
        this->Attr("sorted")
            .AttrType(OPTIONAL)
            .Bool(true);

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "general_topk_apt");
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};

OP_ADD(GeneralTopk);
}  // namespace ops
