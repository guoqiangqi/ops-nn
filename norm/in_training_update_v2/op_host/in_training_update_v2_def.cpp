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
 * \file in_training_update_v2_def.cpp
 * \brief INTrainingUpdateV2 OpDef：7 输入（3 必选 + 4 optional）、2 属性（momentum=0.1 / epsilon=1e-5）、
 *        3 输出，与 canndev 公共 REG_OP(INTrainingUpdateV2) 契约逐项一致；
 *        仅注册 ascend950（arch35），不新增 ACLNN（ACLNNTYPE=aclnn_exclude）。
 */

#include "register/op_def_registry.h"
#include <vector>

namespace ops {
class INTrainingUpdateV2 : public OpDef {
public:
    explicit INTrainingUpdateV2(const char* name) : OpDef(name)
    {
        // 公开支持面（spec）：x/y ∈ {fp16, fp32} × {NCHW, NCDHW, NHWC, NDHWC}；
        // 其余实际输入与统计输出恒 fp32，format 声明为 ND（统计张量布局由 tiling 按 x 的
        // storage format 校验为 T(F)/A(F,B)）。dtype × format 笛卡尔铺开（8 组合）。
        const std::vector<ge::DataType> xDTypes = {
            ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
            ge::DT_FLOAT,   ge::DT_FLOAT,   ge::DT_FLOAT,   ge::DT_FLOAT,
        };
        const std::vector<ge::Format> xFormats = {
            ge::FORMAT_NCHW, ge::FORMAT_NCDHW, ge::FORMAT_NHWC, ge::FORMAT_NDHWC,
            ge::FORMAT_NCHW, ge::FORMAT_NCDHW, ge::FORMAT_NHWC, ge::FORMAT_NDHWC,
        };
        const std::vector<ge::DataType> statDTypes(8, ge::DT_FLOAT);
        const std::vector<ge::Format> statFormats(8, ge::FORMAT_ND);

        this->Input("x")
            .ParamType(REQUIRED)
            .DataType(xDTypes)
            .Format(xFormats)
            .UnknownShapeFormat(xFormats)
            .AutoContiguous();
        this->Input("sum")
            .ParamType(REQUIRED)
            .DataType(statDTypes)
            .Format(statFormats)
            .UnknownShapeFormat(statFormats)
            .AutoContiguous();
        this->Input("square_sum")
            .ParamType(REQUIRED)
            .DataType(statDTypes)
            .Format(statFormats)
            .UnknownShapeFormat(statFormats)
            .AutoContiguous();
        this->Input("gamma")
            .ParamType(OPTIONAL)
            .DataType(statDTypes)
            .Format(statFormats)
            .UnknownShapeFormat(statFormats)
            .AutoContiguous();
        this->Input("beta")
            .ParamType(OPTIONAL)
            .DataType(statDTypes)
            .Format(statFormats)
            .UnknownShapeFormat(statFormats)
            .AutoContiguous();
        this->Input("mean")
            .ParamType(OPTIONAL)
            .DataType(statDTypes)
            .Format(statFormats)
            .UnknownShapeFormat(statFormats)
            .AutoContiguous();
        this->Input("variance")
            .ParamType(OPTIONAL)
            .DataType(statDTypes)
            .Format(statFormats)
            .UnknownShapeFormat(statFormats)
            .AutoContiguous();

        this->Output("y")
            .ParamType(REQUIRED)
            .DataType(xDTypes)
            .Format(xFormats)
            .UnknownShapeFormat(xFormats)
            .AutoContiguous();
        this->Output("batch_mean")
            .ParamType(REQUIRED)
            .DataType(statDTypes)
            .Format(statFormats)
            .UnknownShapeFormat(statFormats)
            .AutoContiguous();
        this->Output("batch_variance")
            .ParamType(REQUIRED)
            .DataType(statDTypes)
            .Format(statFormats)
            .UnknownShapeFormat(statFormats)
            .AutoContiguous();

        // 属性默认值与 canndev REG_OP 严格一致：momentum=0.1，epsilon=0.00001。
        this->Attr("momentum").AttrType(OPTIONAL).Float(0.1f);
        this->Attr("epsilon").AttrType(OPTIONAL).Float(1.0e-5f);

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "in_training_update_v2");
        // 仅 Ascend 950PR/950DT（DAV_3510 / arch35）；不新增 A2/A3 配置（DC-01）。
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};
OP_ADD(INTrainingUpdateV2);
} // namespace ops
