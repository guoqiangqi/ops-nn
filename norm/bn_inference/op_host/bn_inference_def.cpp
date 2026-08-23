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
 * \file bn_inference_def.cpp
 * \brief Ascend 950 operator definition for BNInference.
 */
#include <array>
#include <vector>
#include "register/op_def_registry.h"

namespace ops {
namespace {
struct DtypeCombination {
    ge::DataType x;
    ge::DataType statistics;
    ge::DataType momentum;
    ge::DataType affine;
};

// Keep this table synchronized with 03b_math_spec.yaml.  It intentionally is not a Cartesian product.
const std::array<DtypeCombination, 11> DTYPE_COMBINATIONS = {{
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_BF16},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT},
    {ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16},
    {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16},
}};

const std::array<ge::Format, 4> FEATURE_FORMATS = {ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_NCDHW,
                                                   ge::FORMAT_NDHWC};
} // namespace

class BNInference : public OpDef {
public:
    explicit BNInference(const char* name) : OpDef(name)
    {
        std::vector<ge::DataType> xDtypes;
        std::vector<ge::DataType> statisticDtypes;
        std::vector<ge::DataType> momentumDtypes;
        std::vector<ge::DataType> affineDtypes;
        std::vector<ge::Format> featureFormats;
        std::vector<ge::Format> parameterFormats;
        xDtypes.reserve(FEATURE_FORMATS.size() * DTYPE_COMBINATIONS.size());
        statisticDtypes.reserve(xDtypes.capacity());
        momentumDtypes.reserve(xDtypes.capacity());
        affineDtypes.reserve(xDtypes.capacity());
        featureFormats.reserve(xDtypes.capacity());
        parameterFormats.reserve(xDtypes.capacity());

        for (const ge::Format format : FEATURE_FORMATS) {
            for (const DtypeCombination& combination : DTYPE_COMBINATIONS) {
                xDtypes.push_back(combination.x);
                statisticDtypes.push_back(combination.statistics);
                momentumDtypes.push_back(combination.momentum);
                affineDtypes.push_back(combination.affine);
                featureFormats.push_back(format);
                parameterFormats.push_back(ge::FORMAT_ND);
            }
        }

        this->Input("x")
            .ParamType(REQUIRED)
            .DataType(xDtypes)
            .Format(featureFormats)
            .UnknownShapeFormat(featureFormats)
            .AutoContiguous();
        this->Input("mean")
            .ParamType(REQUIRED)
            .DataType(statisticDtypes)
            .Format(parameterFormats)
            .UnknownShapeFormat(parameterFormats)
            .AutoContiguous();
        this->Input("variance")
            .ParamType(REQUIRED)
            .DataType(statisticDtypes)
            .Format(parameterFormats)
            .UnknownShapeFormat(parameterFormats)
            .AutoContiguous();
        this->Input("momentum")
            .ParamType(REQUIRED)
            .DataType(momentumDtypes)
            .Format(parameterFormats)
            .UnknownShapeFormat(parameterFormats)
            .AutoContiguous();
        this->Input("scale")
            .ParamType(OPTIONAL)
            .DataType(affineDtypes)
            .Format(parameterFormats)
            .UnknownShapeFormat(parameterFormats)
            .AutoContiguous();
        this->Input("offset")
            .ParamType(OPTIONAL)
            .DataType(affineDtypes)
            .Format(parameterFormats)
            .UnknownShapeFormat(parameterFormats)
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType(xDtypes)
            .Format(featureFormats)
            .UnknownShapeFormat(featureFormats)
            .AutoContiguous();

        this->Attr("epsilon").AttrType(OPTIONAL).Float(1e-5f);
        this->Attr("use_global_stats").AttrType(OPTIONAL).Bool(true);
        this->Attr("mode").AttrType(OPTIONAL).Int(1);

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "bn_inference");
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};

OP_ADD(BNInference);
} // namespace ops
