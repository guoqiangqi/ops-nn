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
 * \file ascend_dequant.cpp
 * \brief
 */
#include "register/op_def_registry.h"

namespace ops {
class AscendDequant : public OpDef
{
public:
    explicit AscendDequant(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_NHWC, ge::FORMAT_NCHW, ge::FORMAT_NCDHW, ge::FORMAT_NDHWC})
            .UnknownShapeFormat({ge::FORMAT_NHWC, ge::FORMAT_NCHW, ge::FORMAT_NCDHW, ge::FORMAT_NDHWC});
        this->Input("deq_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_NHWC, ge::FORMAT_NCHW, ge::FORMAT_NCDHW, ge::FORMAT_NDHWC})
            .UnknownShapeFormat({ge::FORMAT_NHWC, ge::FORMAT_NCHW, ge::FORMAT_NCDHW, ge::FORMAT_NDHWC});
        this->Attr("sqrt_mode").AttrType(OPTIONAL).Bool(false);
        this->Attr("relu_flag").AttrType(OPTIONAL).Bool(false);
        this->Attr("dtype").AttrType(OPTIONAL).Int(ge::DT_FLOAT16);

        OpAICoreConfig config_950;
        config_950.DynamicCompileStaticFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(false)
            .NeedCheckSupportFlag(false)
            .ExtendCfgInfo("opFile.value", "ascend_dequant_apt");
        this->AICore().AddConfig("ascend950", config_950);
        this->AICore().AddConfig("mc62cm12a", config_950);
    }
};

OP_ADD(AscendDequant);
} // namespace ops
