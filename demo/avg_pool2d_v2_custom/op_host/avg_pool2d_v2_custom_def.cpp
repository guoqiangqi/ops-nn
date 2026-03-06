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
 * \file avg_pool2d_v2_custom.cpp
 * \brief
 */
#include "register/op_def_registry.h"

namespace ops {
class AvgPool2dV2Custom : public OpDef {
public:
    explicit AvgPool2dV2Custom(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // Attributes
        this->Attr("kernel_size").AttrType(OPTIONAL).Int(3);
        this->Attr("stride").AttrType(OPTIONAL).Int(2);
        this->Attr("padding").AttrType(OPTIONAL).Int(1);
        this->Attr("ceil_mode").AttrType(OPTIONAL).Bool(false);
        this->Attr("count_include_pad").AttrType(OPTIONAL).Bool(true);

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicShapeSupportFlag(true).ExtendCfgInfo("opFile.value", "avg_pool2d_v2_custom_apt");
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};
OP_ADD(AvgPool2dV2Custom);
} // namespace ops
