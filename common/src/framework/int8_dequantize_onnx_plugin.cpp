/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * You should have received a copy of the License along with this program.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE,
 * See the License in the root of the software repository for the full text of the License.
 */

/*!
 * \file int8_dequantize_plugin.cc
 * \brief
 */
#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"
#include "stub_ops.h"
#include "op_nn_proto_extend.h"
#include "quant/ascend_anti_quant/op_graph/ascend_anti_quant_proto.h"

using namespace std;
using namespace ge;
using ge::Operator;
namespace domi {
using json = nlohmann::json;
using OpDesc = std::shared_ptr<ge::OpDesc>;

static Status ParseParamsInt8Dequantize(const ge::Operator& op_src, ge::Operator& op_dest)
{
    float scale = 0.f;
    float offset = 0.f;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (const json& attr : attrs["attribute"]) {
                    const std::string attr_name = attr.value("name", "");
                    if (attr_name.find("scale") != std::string::npos) {
                        // 原实现不校验 type；f 键缺省（proto3 省略 0 值）按 0.0 覆盖
                        if (attr.contains("f")) {
                            // float type in json has accuracy loss, so we use string type to store it
                            std::string scale_str = attr["f"];
                            if (!StrToFloat(scale_str, scale)) {
                                OP_LOGE("ParseParamsInt8Dequantize", "invalid scale value: %s", scale_str.c_str());
                                return FAILED;
                            }
                        } else {
                            scale = 0.f;
                        }
                    }
                    if (attr_name.find("zero_point") != std::string::npos) {
                        offset = static_cast<float>(attr.value("i", static_cast<int64_t>(0)));
                    }
                }
            }
        } catch (const nlohmann::json::exception& e) {
            OP_LOGE("ParseParamsInt8Dequantize", "JSON parse error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE("ParseParamsInt8Dequantize", "get unknown exception, please check compile info json.");
            return FAILED;
        }
    }

    op_dest.DynamicInputRegister("x", 1);
    op_dest.DynamicOutputRegister("y", 1);
    op_dest.SetAttr("original_type", "ai.onnx::11::Int8Dequantize");
    op_dest.SetAttr("scale", scale);
    op_dest.SetAttr("offset", offset);
    op_dest.SetAttr("name", GetOpName(op_src));
    return SUCCESS;
}

static Status ParseOpToGraphInt8Dequantize(const ge::Operator& op, Graph& graph)
{
    std::string ori_name;
    if (op.GetAttr("name", ori_name) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get name from op failed.");
        return FAILED;
    }

    float scale = 0.f;
    float offset = 0.f;
    ge::Operator::OpListInt maxpool_ksize = {1, 1, 1, 1};
    ge::Operator::OpListInt maxpool_strides = {1, 1, 1, 1};
    op.GetAttr("scale", scale);
    op.GetAttr("offset", offset);
    auto data1 = op::Data((ori_name + "_data1").c_str()).set_attr_index(0);
    auto ascend_op = op::AscendAntiQuant((ori_name + "_Int8DeqAscendAntiquant").c_str())
                         .set_input_x(data1)
                         .set_attr_scale(scale)
                         .set_attr_offset(offset)
                         .set_attr_dtype(DT_FLOAT16);
    auto maxpool = op::MaxPool((ori_name + "_Int8DeqAscendMaxpool").c_str())
                       .set_input_x(ascend_op)
                       .set_attr_ksize(maxpool_ksize)
                       .set_attr_strides(maxpool_strides)
                       .set_attr_padding("VALID")
                       .set_attr_data_format("NCHW");
    std::vector<ge::Operator> inputs = {data1};
    std::vector<std::pair<ge::Operator, std::vector<size_t>>> output_indexs;

    output_indexs.emplace_back(maxpool, std::vector<size_t>{0});
    graph.SetInputs(inputs).SetOutputs(output_indexs);
    return SUCCESS;
}

REGISTER_CUSTOM_OP("PartitionedCall")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::Int8Dequantize"), ge::AscendString("ai.onnx::9::Int8Dequantize"),
                   ge::AscendString("ai.onnx::10::Int8Dequantize"), ge::AscendString("ai.onnx::11::Int8Dequantize"),
                   ge::AscendString("ai.onnx::12::Int8Dequantize"), ge::AscendString("ai.onnx::13::Int8Dequantize"),
                   ge::AscendString("ai.onnx::14::Int8Dequantize"), ge::AscendString("ai.onnx::15::Int8Dequantize"),
                   ge::AscendString("ai.onnx::16::Int8Dequantize")})
    .ParseParamsByOperatorFn(ParseParamsInt8Dequantize)
    .ParseOpToGraphFn(ParseOpToGraphInt8Dequantize)
    .ImplyType(ImplyType::TVM);
} // namespace domi
