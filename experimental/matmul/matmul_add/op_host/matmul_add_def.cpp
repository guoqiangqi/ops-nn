/*
 * Copyright (c) 2026 联通（广东）产业互联网有限公司.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "register/op_def_registry.h"

namespace ops {

static const std::initializer_list<ge::DataType> SUPPORTED_DTYPES = {
    ge::DT_FLOAT16, ge::DT_BF16
};

static const std::initializer_list<ge::Format> ND_FORMATS = {
    ge::FORMAT_ND, ge::FORMAT_ND
};

class MatmulAdd : public OpDef {
public:
    explicit MatmulAdd(const char* name) : OpDef(name)
    {
        this->Input("a").ParamType(REQUIRED)
            .DataType(SUPPORTED_DTYPES).Format(ND_FORMATS)
            .UnknownShapeFormat(ND_FORMATS).AutoContiguous();

        this->Input("b").ParamType(REQUIRED)
            .DataType(SUPPORTED_DTYPES).Format(ND_FORMATS)
            .UnknownShapeFormat(ND_FORMATS).AutoContiguous();

        this->Input("bias").ParamType(OPTIONAL)
            .DataType(SUPPORTED_DTYPES).Format(ND_FORMATS)
            .UnknownShapeFormat(ND_FORMATS).AutoContiguous();

        this->Output("y").ParamType(REQUIRED)
            .DataType(SUPPORTED_DTYPES).Format(ND_FORMATS)
            .UnknownShapeFormat(ND_FORMATS).AutoContiguous();

        this->Attr("trans_a").AttrType(OPTIONAL).Bool(false);
        this->Attr("trans_b").AttrType(OPTIONAL).Bool(false);

        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
    }
};

OP_ADD(MatmulAdd);
} // namespace ops
