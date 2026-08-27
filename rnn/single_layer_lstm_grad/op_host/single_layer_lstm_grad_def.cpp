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
 * \file single_layer_lstm_grad_def.cpp
 * \brief
 */

#include "register/op_def_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {
namespace {
constexpr std::initializer_list<ge::DataType> kLstmGradDtypes = {ge::DT_FLOAT, ge::DT_FLOAT16};
constexpr std::initializer_list<ge::Format> kNdFormats = {ge::FORMAT_ND, ge::FORMAT_ND};

void AddRequiredInput(OpDef& op, const char* name)
{
    op.Input(name).ParamType(REQUIRED).DataType(kLstmGradDtypes).Format(kNdFormats).UnknownShapeFormat(kNdFormats);
}

void AddOptionalInput(OpDef& op, const char* name)
{
    op.Input(name).ParamType(OPTIONAL).DataType(kLstmGradDtypes).Format(kNdFormats).UnknownShapeFormat(kNdFormats);
}

void AddRequiredOutput(OpDef& op, const char* name)
{
    op.Output(name).ParamType(REQUIRED).DataType(kLstmGradDtypes).Format(kNdFormats).UnknownShapeFormat(kNdFormats);
}

void AddAicoreConfig(OpDef& op)
{
    OpAICoreConfig aicore_config;
    aicore_config.DynamicCompileStaticFlag(true).DynamicRankSupportFlag(true).DynamicShapeSupportFlag(true);
    op.AICore().AddConfig("ascend910b");
    op.AICore().AddConfig("ascend910_93");
    op.AICore().AddConfig("ascend950");
}
} // namespace

class SingleLayerLstmGrad : public OpDef {
public:
    explicit SingleLayerLstmGrad(const char* name) : OpDef(name)
    {
        AddRequiredInput(*this, "x");
        AddRequiredInput(*this, "w");
        AddOptionalInput(*this, "b");
        AddOptionalInput(*this, "y");
        AddRequiredInput(*this, "init_h");
        AddRequiredInput(*this, "init_c");
        AddRequiredInput(*this, "h");
        AddRequiredInput(*this, "c");
        AddRequiredInput(*this, "dy");
        AddRequiredInput(*this, "dh");
        AddRequiredInput(*this, "dc");
        AddRequiredInput(*this, "i");
        AddRequiredInput(*this, "j");
        AddRequiredInput(*this, "f");
        AddRequiredInput(*this, "o");
        AddRequiredInput(*this, "tanhct");
        AddOptionalInput(*this, "seq_length");
        AddRequiredOutput(*this, "dw");
        AddRequiredOutput(*this, "db");
        AddRequiredOutput(*this, "dx");
        AddRequiredOutput(*this, "dh_prev");
        AddRequiredOutput(*this, "dc_prev");
        this->Attr("direction").AttrType(OPTIONAL).String("UNIDIRECTIONAL");
        this->Attr("gate_order").AttrType(OPTIONAL).String("ijfo");
        AddAicoreConfig(*this);
    }
};

OP_ADD(SingleLayerLstmGrad);
} // namespace ops
