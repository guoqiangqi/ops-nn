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
 * \file fake_mx_quant.cpp
 * \brief
 */

#include "register/op_def_registry.h"

namespace ops {
static constexpr int32_t DEFAULT_QUANT_DATA_TYPE = 40;
static constexpr int32_t DEFAULT_SCALE_ALG = 0;
static constexpr float DEFAULT_DST_MAX_VALUE = 0.0;

static const std::vector<ge::DataType> fakeMxQuantXDataType = {ge::DT_FLOAT16, ge::DT_BF16};

static const std::vector<ge::DataType> fakeMxQuantYDataType = {ge::DT_FLOAT16, ge::DT_BF16};

static const std::vector<ge::Format> fakeMxQuantNDFormat = {ge::FORMAT_ND, ge::FORMAT_ND};

class FakeMxQuant : public OpDef {
public:
    explicit FakeMxQuant(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType(fakeMxQuantXDataType)
            .Format(fakeMxQuantNDFormat)
            .UnknownShapeFormat(fakeMxQuantNDFormat)
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType(fakeMxQuantYDataType)
            .Format(fakeMxQuantNDFormat)
            .UnknownShapeFormat(fakeMxQuantNDFormat);
        this->Attr("round_mode").AttrType(OPTIONAL).String("rint");
        this->Attr("quant_data_type").AttrType(OPTIONAL).Int(DEFAULT_QUANT_DATA_TYPE);
        this->Attr("scale_alg").AttrType(OPTIONAL).Int(DEFAULT_SCALE_ALG);
        this->Attr("dst_max_value").AttrType(OPTIONAL).Float(DEFAULT_DST_MAX_VALUE);

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "fake_mx_quant");
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};

OP_ADD(FakeMxQuant);
} // namespace ops