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
 * \file embedding_sparse_backward_custom_def.cpp
 * \brief
 */
#include "register/op_def_registry.h"

namespace ops {
class EmbeddingSparseBackwardCustom : public OpDef {
public:
    explicit EmbeddingSparseBackwardCustom(const char* name) : OpDef(name)
    {
        this->Input("grad_output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        this->Input("indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("grad_weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Attr("num_weights")
            .AttrType(REQUIRED)
            .Int();

        this->Attr("padding_idx")
            .AttrType(OPTIONAL)
            .Int(-1);

        this->Attr("scale_grad_by_freq")
            .AttrType(OPTIONAL)
            .Bool(false);

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicShapeSupportFlag(true)
            .ExtendCfgInfo("opFile.value", "embedding_sparse_backward_custom_apt");
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};
OP_ADD(EmbeddingSparseBackwardCustom);
} // namespace ops
