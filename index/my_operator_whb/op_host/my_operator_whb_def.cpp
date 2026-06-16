/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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
 * \file my_operator_whb_def.cpp
 * \brief
 */
#include "register/op_def_registry.h"

namespace ops {
class MyOperatorWHB : public OpDef {
    static const uint32_t MY_OPERATOR_X2_DEFAULT = 0;
public:
    explicit MyOperatorWHB(const char* name) : OpDef(name)
    {
        this->Input("x1")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND, ge::FORMAT_ND});


        this->Input("x3")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND, ge::FORMAT_ND})
        .ValueDepend(OPTIONAL);

        this->Output("y")
        .Follow("x1", FollowType::DTYPE)
        .Follow("x1", FollowType::FORMAT);


        OpAICoreConfig config;
        config.Input("x1")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT})
        .Format({ge::FORMAT_ND});

        config.Input("x3")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT})
        .Format({ge::FORMAT_ND})
        .ValueDepend(OPTIONAL);

        config.Output("y")
        .Follow("x1", FollowType::DTYPE)
        .Follow("x1", FollowType::FORMAT);
        
        this->Attr("x2").AttrType(REQUIRED).Int(MY_OPERATOR_X2_DEFAULT);

        this->AICore().AddConfig("ascend910_93");
        this->AICore().AddConfig("ascend910b", config);
        this->AICore().AddConfig("ascend950");
        
    }
};

OP_ADD(MyOperatorWHB);
}