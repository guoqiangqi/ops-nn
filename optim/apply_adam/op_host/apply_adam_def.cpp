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
 * \file apply_adam_def.cpp
 * \brief apply_adam_def source file
 */
#include "register/op_def_registry.h"

namespace ops {
static const std::vector<ge::DataType> dataType = {
    ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT   
};

static const std::vector<ge::Format> dataFormat = {
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND
};

static const std::vector<ge::Format> paraFormat = {
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND
};

class ApplyAdam : public OpDef {
public:
    explicit ApplyAdam(const char* name) : OpDef(name)
    {
        this->Input("var")
            .ParamType(REQUIRED)
            .DataType(dataType)
            .Format(dataFormat)
            .UnknownShapeFormat(dataFormat);
        this->Input("m")
            .ParamType(REQUIRED)
            .DataType(dataType)
            .Format(dataFormat)
            .UnknownShapeFormat(dataFormat);
        this->Input("v")
            .ParamType(REQUIRED)
            .DataType(dataType)
            .Format(dataFormat)
            .UnknownShapeFormat(dataFormat);
        this->Input("beta1_power")
            .ParamType(REQUIRED)
            .DataType(dataType)
            .Format(paraFormat)
            .UnknownShapeFormat(paraFormat);
        this->Input("beta2_power")
            .ParamType(REQUIRED)
            .DataType(dataType)
            .Format(paraFormat)
            .UnknownShapeFormat(paraFormat);
        this->Input("lr")
            .ParamType(REQUIRED)
            .DataType(dataType)
            .Format(paraFormat)
            .UnknownShapeFormat(paraFormat);
        this->Input("beta1")
            .ParamType(REQUIRED)
            .DataType(dataType)
            .Format(paraFormat)
            .UnknownShapeFormat(paraFormat);
        this->Input("beta2")
            .ParamType(REQUIRED)
            .DataType(dataType)
            .Format(paraFormat)
            .UnknownShapeFormat(paraFormat);
        this->Input("epsilon")
            .ParamType(REQUIRED)
            .DataType(dataType)
            .Format(paraFormat)
            .UnknownShapeFormat(paraFormat);
        this->Input("grad")
            .ParamType(REQUIRED)
            .DataType(dataType)
            .Format(dataFormat)
            .UnknownShapeFormat(dataFormat);
        this->Output("var")
            .ParamType(REQUIRED)
            .DataType(dataType)
            .Format(dataFormat)
            .UnknownShapeFormat(dataFormat);
        this->Output("m")
            .ParamType(REQUIRED)
            .DataType(dataType)
            .Format(dataFormat)
            .UnknownShapeFormat(dataFormat);
        this->Output("v")
            .ParamType(REQUIRED)
            .DataType(dataType)
            .Format(dataFormat)
            .UnknownShapeFormat(dataFormat);

        this->Attr("use_locking").AttrType(OPTIONAL).Bool(false);
        this->Attr("use_nesterov").AttrType(OPTIONAL).Bool(false);

        OpAICoreConfig aicore_config;
        aicore_config.DynamicCompileStaticFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .PrecisionReduceFlag(false)
            .ExtendCfgInfo("opFile.value", "apply_adam_apt");
        this->AICore().AddConfig("ascend950", aicore_config);
    }
};

OP_ADD(ApplyAdam);
}