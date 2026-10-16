/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mlp_random_normal_def.cpp
 * \brief MlpRandomNormal 算子原型定义：原地（in-place）填充 N(mean, std) 随机数
 */

#include "register/op_def_registry.h"

namespace ops {
class MlpRandomNormal : public OpDef {
public:
    explicit MlpRandomNormal(const char* name) : OpDef(name)
    {
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("count").Int();
        this->Attr("dims").Int();
        this->Attr("seed").Int();
        this->Attr("offset").AttrType(OPTIONAL).Int(0);
        this->Attr("mean").AttrType(OPTIONAL).Float(0.0);
        this->Attr("std_val").AttrType(OPTIONAL).Float(1.0);
        this->Attr("global_stride").AttrType(REQUIRED).ListInt();
        this->Attr("local_shape").AttrType(REQUIRED).ListInt();
        this->Attr("global_start_offset").AttrType(REQUIRED).ListInt();

        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
    }
};

OP_ADD(MlpRandomNormal);
} // namespace ops
