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
 * \file fused_patch_mlp_def.cpp
 * \brief aicore info for fused_patch_mlp op
 */

#include "register/op_def_registry.h"

namespace ops {

// x/weights/y 支持 FLOAT16 / FLOAT(fp32) / BF16 三种（组合顺序：fp16, fp32, bf16）
static const std::vector<ge::DataType> kDtypes = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16};
// biases：bf16 组合下必须为 FLOAT——bf16 matmul 的 bias 表(C2)是 fp32，硬件不支持 bf16->float 的 C1->C2 搬运
static const std::vector<ge::DataType> kBiasDtypes = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT};
static const std::vector<ge::Format> kFormats = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};

class FusedPatchMlp : public OpDef {
public:
    explicit FusedPatchMlp(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType(kDtypes)
            .Format(kFormats)
            .UnknownShapeFormat(kFormats)
            .AutoContiguous();

        this->Input("weights")
            .ParamType(REQUIRED)
            .DataType(kDtypes)
            .Format(kFormats)
            .UnknownShapeFormat(kFormats)
            .AutoContiguous();

        this->Input("biases")
            .ParamType(REQUIRED)
            .DataType(kBiasDtypes)
            .Format(kFormats)
            .UnknownShapeFormat(kFormats)
            .AutoContiguous();

        this->Output("y").ParamType(REQUIRED).DataType(kDtypes).Format(kFormats).UnknownShapeFormat(kFormats);

        this->Attr("num_layers").AttrType(REQUIRED).Int();

        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(FusedPatchMlp);
} // namespace ops
