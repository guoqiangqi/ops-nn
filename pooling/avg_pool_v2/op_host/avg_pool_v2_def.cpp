/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file avg_pool_v2_def.cpp
 * \brief
 */
#include "register/op_def_registry.h"

namespace ops {

class AvgPoolV2 : public OpDef {
public:
    const std::vector<ge::DataType> AvgPoolV2XDataType = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16};
    const std::vector<ge::Format> AvgPoolV2XFormat = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};
    explicit AvgPoolV2(const char* name) : OpDef(name) {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType(AvgPoolV2XDataType)
            .Format(AvgPoolV2XFormat)
            .UnknownShapeFormat(AvgPoolV2XFormat)
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType(AvgPoolV2XDataType)
            .Format(AvgPoolV2XFormat)
            .UnknownShapeFormat(AvgPoolV2XFormat)
            .AutoContiguous();
        this->Attr("ksize")
            .AttrType(REQUIRED)
            .ListInt();
        this->Attr("strides")
            .AttrType(REQUIRED)
            .ListInt();
        this->Attr("padding_mode")
            .AttrType(OPTIONAL)
            .String("CALCULATED");
        this->Attr("pads")
            .AttrType(OPTIONAL)
            .ListInt({0, 0, 0, 0});
        this->Attr("data_format")
            .AttrType(OPTIONAL)
            .String("NCHW");
        this->Attr("global_pooling")
            .AttrType(OPTIONAL)
            .Bool(false);
        this->Attr("ceil_mode")
            .AttrType(OPTIONAL)
            .Bool(false);
        this->Attr("exclusive")
            .AttrType(OPTIONAL)
            .Bool(true);
        this->Attr("divisor_override")
            .AttrType(OPTIONAL)
            .Int(0);

        OpAICoreConfig aiCoreConfig;
        aiCoreConfig.DynamicCompileStaticFlag(true)
              .DynamicFormatFlag(false)
              .DynamicRankSupportFlag(true)
              .DynamicShapeSupportFlag(true)
              .NeedCheckSupportFlag(false)
              .PrecisionReduceFlag(true)
              .ExtendCfgInfo("opFile.value", "avg_pool_v2_apt");
        this->AICore().AddConfig("ascend950", aiCoreConfig);
    }
};

OP_ADD(AvgPoolV2);
}  // namespace ops
