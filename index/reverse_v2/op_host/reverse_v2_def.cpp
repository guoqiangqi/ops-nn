/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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
 * \file reverse_v2_def.cpp
 * \brief reverse_v2 op host
 */

#include "register/op_def_registry.h"

namespace ops {
static const std::vector<ge::DataType> inputAndOutputDataType = {
    ge::DT_INT8, ge::DT_UINT8, ge::DT_INT16, ge::DT_UINT16, 
    ge::DT_INT32, ge::DT_UINT32, ge::DT_INT64, ge::DT_UINT64,
    ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_DOUBLE, 
    ge::DT_BOOL, ge::DT_COMPLEX64,
    ge::DT_INT8, ge::DT_UINT8, ge::DT_INT16, ge::DT_UINT16, 
    ge::DT_INT32, ge::DT_UINT32, ge::DT_INT64, ge::DT_UINT64,
    ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_DOUBLE, 
    ge::DT_BOOL, ge::DT_COMPLEX64};

static const std::vector<ge::DataType> axisDataType = {
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
    ge::DT_INT32, ge::DT_INT32,
    ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
    ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
    ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
    ge::DT_INT64, ge::DT_INT64};

static const std::vector<ge::Format> inputAndOutputFormat = {
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND};

class ReverseV2 : public OpDef {
    public:
        explicit ReverseV2(const char* name) : OpDef(name)
        {
            this->Input("x")
                    .ParamType(REQUIRED)
                    .DataType(inputAndOutputDataType)
                    .Format(inputAndOutputFormat)
                    .UnknownShapeFormat(inputAndOutputFormat);
            this->Input("axis")
                    .ParamType(REQUIRED)
                    .ValueDepend(REQUIRED)
                    .DataType(axisDataType)
                    .Format(inputAndOutputFormat)
                    .UnknownShapeFormat(inputAndOutputFormat);
            this->Output("y")
                    .ParamType(REQUIRED)
                    .DataType(inputAndOutputDataType)
                    .Format(inputAndOutputFormat)
                    .UnknownShapeFormat(inputAndOutputFormat);
            OpAICoreConfig aicoreConfig;
            aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "reverse_v2_apt");
            this->AICore().AddConfig("ascend950", aicoreConfig);
            this->AICore().AddConfig("mc62cm12a", aicoreConfig);
        }
    };
    OP_ADD(ReverseV2);
}