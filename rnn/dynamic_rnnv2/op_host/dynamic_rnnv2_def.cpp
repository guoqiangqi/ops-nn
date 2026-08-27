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
 * \file dynamic_rnn_def.cpp
 * \brief
 */
#include "register/op_def_registry.h"
#include "graph/operator.h"

namespace {
constexpr int32_t DYNAMIC_DIM = -1;
constexpr int32_t UNKNOW_DIM = -2;

const std::string kXFormat = "\"FRACTAL_NZ,FRACTAL_NZ,FRACTAL_NZ,FRACTAL_NZ\"";
const std::string kWFormat = "\"FRACTAL_ZN_RNN,FRACTAL_ZN_RNN,FRACTAL_ZN_RNN,FRACTAL_ZN_RNN\"";
const std::string kBFormat = "\"ND_RNN_BIAS,ND_RNN_BIAS,ND_RNN_BIAS,ND_RNN_BIAS\"";
const std::string kSeqFormat = "\"ND,ND,FRACTAL_NZ,FRACTAL_NZ\"";
const std::string kMaskFormat = "\"ND,ND,ND,ND\"";
const std::string kXDtype = "\"float16,float16,float16,float16\"";
const std::string kBDtype = "\"float32,float16,float32,float16\"";
const std::string kSeqDtype = "\"int32,int32,float16,float16\"";
const std::string kMaskDtype = "\"uint8,uint8,uint8,uint8\"";

template <typename T>
std::string TbeGetName(const T& op)
{
    ge::AscendString op_ascend_name;
    ge::graphStatus ret = op.GetName(op_ascend_name);
    if (ret != ge::GRAPH_SUCCESS) {
        std::string op_name = "None";
        return op_name;
    }
    return op_ascend_name.GetString();
}

bool IsDynamicShape(const ge::Shape& inputShape)
{
    size_t dimNum = inputShape.GetDimNum();
    for (size_t i = 0; i < dimNum; i++) {
        if (inputShape.GetDim(i) == DYNAMIC_DIM || inputShape.GetDim(i) == UNKNOW_DIM) {
            return true;
        }
    }
    return false;
}

std::string GetDynamicFormatJson()
{
    return "{\"input0\":{\"name\":\"x\", \"dtype\":\"float32,float16\", \"format\":\"ND,ND\", "
           "\"unknownshape_format\":\"ND,ND\"},"
           "\"input1\":{\"name\":\"weight_input\", \"dtype\":\"float32,float16\", \"format\":\"ND,ND\", "
           "\"unknownshape_format\":\"ND,ND\"},"
           "\"input2\":{\"name\":\"weight_hidden\", \"dtype\":\"float32,float16\", \"format\":\"ND,ND\", "
           "\"unknownshape_format\":\"ND,ND\"},"
           "\"input3\":{\"name\":\"b\", \"dtype\":\"float32,float16\", \"format\":\"ND,ND\", "
           "\"unknownshape_format\":\"ND,ND\"},"
           "\"input4\":{\"name\":\"seq_length\", \"dtype\":\"float32,float16\", \"format\":\"ND,ND\", "
           "\"unknownshape_format\":\"ND,ND\"},"
           "\"input5\":{\"name\":\"init_h\", \"dtype\":\"float32,float16\", \"format\":\"ND,ND\", "
           "\"unknownshape_format\":\"ND,ND\"},"
           "\"input6\":{\"name\":\"init_c\", \"dtype\":\"float32,float16\", \"format\":\"ND,ND\", "
           "\"unknownshape_format\":\"ND,ND\"},"
           "\"input7\":{\"name\":\"wci\", \"dtype\":\"float32,float16\", \"format\":\"ND,ND\", "
           "\"unknownshape_format\":\"ND,ND\"},"
           "\"input8\":{\"name\":\"wcf\", \"dtype\":\"float32,float16\", \"format\":\"ND,ND\", "
           "\"unknownshape_format\":\"ND,ND\"},"
           "\"input9\":{\"name\":\"wco\", \"dtype\":\"float32,float16\", \"format\":\"ND,ND\", "
           "\"unknownshape_format\":\"ND,ND\"},"
           "\"input10\":{\"name\":\"mask\", \"dtype\":\"uint8,uint8\", \"format\":\"ND,ND\", "
           "\"unknownshape_format\":\"ND,ND\"},"
           "\"output0\":{\"name\":\"y\", \"dtype\":\"float32,float16\", \"format\":\"ND,ND\", "
           "\"unknownshape_format\":\"ND,ND\"},"
           "\"output1\":{\"name\":\"output_h\", \"dtype\":\"float32,float16\", \"format\":\"ND,ND\", "
           "\"unknownshape_format\":\"ND,ND\"},"
           "\"output2\":{\"name\":\"output_c\", \"dtype\":\"float32,float16\", \"format\":\"ND,ND\", "
           "\"unknownshape_format\":\"ND,ND\"},"
           "\"output3\":{\"name\":\"i\", \"dtype\":\"float32,float16\", \"format\":\"ND,ND\", "
           "\"unknownshape_format\":\"ND,ND\"},"
           "\"output4\":{\"name\":\"j\", \"dtype\":\"float32,float16\", \"format\":\"ND,ND\", "
           "\"unknownshape_format\":\"ND,ND\"},"
           "\"output5\":{\"name\":\"f\", \"dtype\":\"float32,float16\", \"format\":\"ND,ND\", "
           "\"unknownshape_format\":\"ND,ND\"},"
           "\"output6\":{\"name\":\"o\", \"dtype\":\"float32,float16\", \"format\":\"ND,ND\", "
           "\"unknownshape_format\":\"ND,ND\"},"
           "\"output7\":{\"name\":\"tanhc\", \"dtype\":\"float32,float16\", \"format\":\"ND,ND\", "
           "\"unknownshape_format\":\"ND,ND\"}}";
}

std::string GetStaticInputsJson()
{
    return "{\"input0\":{\"name\":\"x\", \"dtype\":" + kXDtype + ", \"format\":" + kXFormat +
           ", \"unknownshape_format\":\"ND,ND,ND,ND\"},"
           "\"input1\":{\"name\":\"weight_input\", \"dtype\":" +
           kXDtype + ", \"format\":" + kWFormat +
           ", \"unknownshape_format\":\"ND,ND,ND,ND\"},"
           "\"input2\":{\"name\":\"weight_hidden\", \"dtype\":" +
           kXDtype + ", \"format\":" + kWFormat +
           ", \"unknownshape_format\":\"ND,ND,ND,ND\"},"
           "\"input3\":{\"name\":\"b\", \"dtype\":" +
           kBDtype + ", \"format\":" + kBFormat +
           ", \"unknownshape_format\":\"ND,ND,ND,ND\"},"
           "\"input4\":{\"name\":\"seq_length\", \"dtype\":" +
           kSeqDtype + ", \"format\":" + kSeqFormat +
           ", \"unknownshape_format\":\"ND,ND,ND,ND\"},"
           "\"input5\":{\"name\":\"init_h\", \"dtype\":" +
           kXDtype + ", \"format\":" + kXFormat +
           ", \"unknownshape_format\":\"ND,ND,ND,ND\"},"
           "\"input6\":{\"name\":\"init_c\", \"dtype\":" +
           kBDtype + ", \"format\":" + kXFormat +
           ", \"unknownshape_format\":\"ND,ND,ND,ND\"},"
           "\"input7\":{\"name\":\"wci\", \"dtype\":" +
           kXDtype + ", \"format\":" + kXFormat +
           ", \"unknownshape_format\":\"ND,ND,ND,ND\"},"
           "\"input8\":{\"name\":\"wcf\", \"dtype\":" +
           kXDtype + ", \"format\":" + kXFormat +
           ", \"unknownshape_format\":\"ND,ND,ND,ND\"},"
           "\"input9\":{\"name\":\"wco\", \"dtype\":" +
           kXDtype + ", \"format\":" + kXFormat +
           ", \"unknownshape_format\":\"ND,ND,ND,ND\"},"
           "\"input10\":{\"name\":\"mask\", \"dtype\":" +
           kMaskDtype + ", \"format\":" + kMaskFormat + ", \"unknownshape_format\":\"ND,ND,ND,ND\"},";
}

std::string GetStaticOutputsJson()
{
    return "\"output0\":{\"name\":\"y\", \"dtype\":" + kBDtype + ", \"format\":" + kXFormat +
           ", \"unknownshape_format\":\"ND,ND,ND,ND\"},"
           "\"output1\":{\"name\":\"output_h\", \"dtype\":" +
           kXDtype + ", \"format\":" + kXFormat +
           ", \"unknownshape_format\":\"ND,ND,ND,ND\"},"
           "\"output2\":{\"name\":\"output_c\", \"dtype\":" +
           kBDtype + ", \"format\":" + kXFormat +
           ", \"unknownshape_format\":\"ND,ND,ND,ND\"},"
           "\"output3\":{\"name\":\"i\", \"dtype\":" +
           kBDtype + ", \"format\":" + kXFormat +
           ", \"unknownshape_format\":\"ND,ND,ND,ND\"},"
           "\"output4\":{\"name\":\"j\", \"dtype\":" +
           kBDtype + ", \"format\":" + kXFormat +
           ", \"unknownshape_format\":\"ND,ND,ND,ND\"},"
           "\"output5\":{\"name\":\"f\", \"dtype\":" +
           kBDtype + ", \"format\":" + kXFormat +
           ", \"unknownshape_format\":\"ND,ND,ND,ND\"},"
           "\"output6\":{\"name\":\"o\", \"dtype\":" +
           kBDtype + ", \"format\":" + kXFormat +
           ", \"unknownshape_format\":\"ND,ND,ND,ND\"},"
           "\"output7\":{\"name\":\"tanhc\", \"dtype\":" +
           kBDtype + ", \"format\":" + kXFormat + ", \"unknownshape_format\":\"ND,ND,ND,ND\"}}";
}

std::string GetStaticFormatJson() { return GetStaticInputsJson() + GetStaticOutputsJson(); }

} // namespace
namespace optiling {
ge::graphStatus OpSelectFormatRnnV2(const ge::Operator& op, ge::AscendString& result)
{
    ge::Shape inputShape = op.GetInputDesc(0).GetShape();
    std::string resJsonStr = IsDynamicShape(inputShape) ? GetDynamicFormatJson() : GetStaticFormatJson();
    result = ge::AscendString(resJsonStr.c_str());

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
namespace {
constexpr std::initializer_list<ge::DataType> kRnnDtypes = {ge::DT_FLOAT16, ge::DT_FLOAT};
constexpr std::initializer_list<ge::DataType> kMaskDtypes = {ge::DT_UINT8, ge::DT_UINT8};
constexpr std::initializer_list<ge::Format> kNdFormats = {ge::FORMAT_ND, ge::FORMAT_ND};

void AddRequiredInput(OpDef& op, const char* name)
{
    op.Input(name).ParamType(REQUIRED).DataType(kRnnDtypes).Format(kNdFormats).UnknownShapeFormat(kNdFormats);
}

void AddOptionalInput(OpDef& op, const char* name)
{
    op.Input(name).ParamType(OPTIONAL).DataType(kRnnDtypes).Format(kNdFormats).UnknownShapeFormat(kNdFormats);
}

void AddOptionalMaskInput(OpDef& op, const char* name)
{
    op.Input(name).ParamType(OPTIONAL).DataType(kMaskDtypes).Format(kNdFormats).UnknownShapeFormat(kNdFormats);
}

void AddRequiredOutput(OpDef& op, const char* name)
{
    op.Output(name).ParamType(REQUIRED).DataType(kRnnDtypes).Format(kNdFormats).UnknownShapeFormat(kNdFormats);
}

void AddAicoreConfig(OpDef& op)
{
    OpAICoreConfig aicore_config;
    aicore_config.DynamicCompileStaticFlag(true)
        .DynamicFormatFlag(true)
        .DynamicRankSupportFlag(true)
        .DynamicShapeSupportFlag(true)
        .ExtendCfgInfo("opInterface.value", "dynamic_rnn_v2")
        .ExtendCfgInfo("opFile.value", "dynamic_rnn_v2_910b");

    op.AICore().AddConfig("ascend910b", aicore_config);
    op.AICore().AddConfig("ascend910_93", aicore_config);
}
} // namespace

class DynamicRNNV2 : public OpDef {
public:
    explicit DynamicRNNV2(const char* name) : OpDef(name)
    {
        AddRequiredInput(*this, "x");
        AddRequiredInput(*this, "weight_input");
        AddRequiredInput(*this, "weight_hidden");
        AddOptionalInput(*this, "b");
        AddOptionalInput(*this, "seq_length");
        AddOptionalInput(*this, "init_h");
        AddOptionalInput(*this, "init_c");
        AddOptionalInput(*this, "wci");
        AddOptionalInput(*this, "wcf");
        AddOptionalInput(*this, "wco");
        AddOptionalMaskInput(*this, "mask");
        AddRequiredOutput(*this, "y");
        AddRequiredOutput(*this, "output_h");
        AddRequiredOutput(*this, "output_c");
        AddRequiredOutput(*this, "i");
        AddRequiredOutput(*this, "j");
        AddRequiredOutput(*this, "f");
        AddRequiredOutput(*this, "o");
        AddRequiredOutput(*this, "tanhc");
        this->Attr("cell_type").AttrType(REQUIRED).String("LSTM");
        this->Attr("direction").AttrType(REQUIRED).String("UNIDIRECTIONAL");
        this->Attr("cell_depth").AttrType(REQUIRED).Int(1);
        this->Attr("use_peephole").AttrType(REQUIRED).Bool(false);
        this->Attr("keep_prob").AttrType(REQUIRED).Float(1.0);
        this->Attr("cell_clip").AttrType(REQUIRED).Float(-1.0);
        this->Attr("num_proj").AttrType(REQUIRED).Int(0);
        this->Attr("time_major").AttrType(REQUIRED).Bool(true);
        this->Attr("activation").AttrType(REQUIRED).String("tanh");
        this->Attr("recurrent_activation").AttrType(REQUIRED).String("sigmoid");
        this->Attr("forget_bias").AttrType(REQUIRED).Float(0.0);
        this->Attr("gate_order").AttrType(REQUIRED).String("ijfo");
        this->Attr("stateful").AttrType(REQUIRED).Bool(false);
        this->Attr("merge_mode").AttrType(REQUIRED).String("concat");
        this->Attr("is_training").AttrType(REQUIRED).Bool(true);
        AddAicoreConfig(*this);
    }
};

OP_ADD(DynamicRNNV2);
} // namespace ops
