/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file int8_dequantize_plugin.cc
 * \brief
 */
#include "plugin_util.h"
#include "nn_onnx_plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "graph/graph.h"
#include "nlohmann/json.hpp"
#include "stub_ops.h"
#include "pooling/max_pool_v3/op_graph/max_pool_proto.h"
#include "quant/ascend_anti_quant/op_graph/ascend_anti_quant_proto.h"

using namespace std;
using namespace ge;
using ge::Operator;
namespace domi {
using json = nlohmann::json;

static Status ParseParamsInt8Dequantize(const ge::Operator& op_src, ge::Operator& op_dest)
{
    float scale = 0.f;
    float offset = 0.f;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            const char* attrs_cstr = attrs_string.GetString();
            if (attrs_cstr == nullptr) {
                return FAILED;
            }
            json attrs = json::parse(attrs_cstr);
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (json& attr : attrs["attribute"]) {
                    if (!attr.is_object()) {
                        continue;
                    }
                    const std::string attr_name = attr.value("name", "");
                    // 按属性名子串匹配，且两处为独立 if：同一个名字同时命中两个子串时两处都更新。
                    if (attr_name.find("scale") != std::string::npos) {
                        if (attr.contains("f")) {
                            // 标量浮点在 JSON 中以字符串承载
                            const std::string scale_str = attr["f"].get<std::string>();
                            if (!StrToFloat(scale_str, scale)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid scale value: %s", scale_str.c_str());
                                return FAILED;
                            }
                        } else {
                            // GE 序列化 float 属性时会省略值为 0 的 "f" 字段，此时实际值为 0，不能保留此前读到的值
                            scale = 0.0f;
                        }
                    }
                    if (attr_name.find("zero_point") != std::string::npos) {
                        // 同 scale：属性在而 "i" 键缺省时取值为 0，不保留此前读到的值
                        offset = static_cast<float>(attr.contains("i") ? attr["i"].get<int64_t>() : 0);
                    }
                }
            }
        } catch (const nlohmann::json::exception& e) {
            OP_LOGE(GetOpName(op_dest).c_str(), "JSON parse error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE(GetOpName(op_dest).c_str(), "get unknown exception, please check compile info json.");
            return FAILED;
        }
    }

    op_dest.DynamicInputRegister("x", 1);
    op_dest.DynamicOutputRegister("y", 1);
    op_dest.SetAttr("original_type", "ai.onnx::11::Int8Dequantize");
    op_dest.SetAttr("scale", scale);
    op_dest.SetAttr("offset", offset);
    // 节点名取 op_src 的算子名
    std::string onnx_op_name;
    if (GetOpNameChecked(op_src, onnx_op_name) != SUCCESS) {
        return FAILED;
    }
    op_dest.SetAttr("name", onnx_op_name);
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
