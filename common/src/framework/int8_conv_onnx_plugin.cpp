/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <map>
#include <string>
#include <vector>

#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "graph/graph.h"
#include "stub_ops.h"
#include "nlohmann/json.hpp"
#include "quant/ascend_dequant/op_graph/ascend_dequant_proto.h"
#include "quant/ascend_quant/op_graph/ascend_quant_proto.h"
#include "conv/conv2d/op_graph/conv2d_proto.h"

using namespace ge;

namespace {
constexpr int INSERT_INDEX = 2;
constexpr int SCALE_INDEX = 2;
} // namespace

namespace domi {
using json = nlohmann::json;

// 对应迁移前 ge::onnx::AttributeProto 的 type 取值
static const int32_t ATTR_TYPE_FLOAT = 1;
static const int32_t ATTR_TYPE_INT = 2;
static const int32_t ATTR_TYPE_STRING = 3;
static const int32_t ATTR_TYPE_INTS = 7;

// 解耦 protobuf 后内联原 onnx_common.h 中的 CreateScalar
template <typename T>
inline ge::Tensor CreateScalar(T val, ge::DataType dtype, ge::Format format = ge::FORMAT_ND)
{
    std::vector<int64_t> dims_scalar = {};
    ge::Shape shape(dims_scalar);
    ge::TensorDesc desc(shape, format, dtype);
    ge::Tensor tensor(desc, reinterpret_cast<uint8_t*>(&val), sizeof(T));
    return tensor;
}

// 解耦 protobuf 后内联原 onnx_common.h 中 ChangeFormatFromOnnx 的逻辑
static Status ChangeFormatFromOnnx(ge::Operator& op, const int idx, ge::Format format, bool is_input)
{
    if (is_input) {
        // op 未挂接该位置的输入描述时（如 UT 中的裸 Operator）无可改写的描述，跳过
        if (static_cast<size_t>(idx) >= op.GetInputsSize()) {
            return SUCCESS;
        }
        ge::TensorDesc org_tensor = op.GetInputDesc(idx);
        org_tensor.SetOriginFormat(format);
        org_tensor.SetFormat(format);
        auto ret = op.UpdateInputDesc(idx, org_tensor);
        if (ret != ge::GRAPH_SUCCESS) {
            OP_LOGE(GetOpName(op).c_str(), "change input format failed.");
            return FAILED;
        }
    } else {
        // op 未挂接该位置的输出描述时（如裸 Operator）无可改写的描述，跳过
        if (static_cast<size_t>(idx) >= op.GetOutputsSize()) {
            return SUCCESS;
        }
        ge::TensorDesc org_tensor_y = op.GetOutputDesc(idx);
        org_tensor_y.SetOriginFormat(format);
        org_tensor_y.SetFormat(format);
        auto ret_y = op.UpdateOutputDesc(idx, org_tensor_y);
        if (ret_y != ge::GRAPH_SUCCESS) {
            OP_LOGE(GetOpName(op).c_str(), "change output format failed.");
            return FAILED;
        }
    }
    return SUCCESS;
}

// GE 序列化空列表属性时会省略 "ints" 字段，此时等价于空列表
static void AppendIntsFromAttr(const json& attr, std::vector<int>& values)
{
    if (attr.contains("ints") && attr["ints"].is_array()) {
        for (const json& value : attr["ints"]) {
            values.push_back(static_cast<int>(value.get<int64_t>()));
        }
    }
}

// GE 序列化 float 属性时以字符串承载 "f"，值为 0 时会省略该字段，此时取值为 0，不回落默认值
static Status GetFloatFromAttr(const json& attr, const std::string& attr_name, ge::Operator& op_dest, float& value)
{
    if (!attr.contains("f")) {
        value = 0.0f;
        return SUCCESS;
    }
    const std::string value_str = attr["f"];
    if (!StrToFloat(value_str, value)) {
        OP_LOGE(GetOpName(op_dest).c_str(), "invalid float value of attr %s: %s", attr_name.c_str(),
                value_str.c_str());
        return FAILED;
    }
    return SUCCESS;
}

struct OnnxInt8ConvInfo {
    int groups = 1;
    int64_t Y_zero_point = 0;
    float Y_scale = 0.0;
    std::string order = "NCHW";
    std::vector<float> scale = {};
    std::vector<int> strides = {};
    std::vector<int> pads = {};
    std::vector<int> dilations = {};
};

static Status SetInt8ConvInfo(const ge::Operator& op_src, ge::Operator& op_dest, OnnxInt8ConvInfo& tbeAttr)
{
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                // 迁移前为逐条扫描的顺序 if/else 链、无 break：同名标量属性后者生效、列表属性追加；
                // 属性 type 与算子声明不符时按缺失处理
                for (json& attr : attrs["attribute"]) {
                    if (!attr.is_object()) {
                        continue;
                    }
                    const std::string attr_name = attr.value("name", "");
                    const int32_t attr_type = attr.contains("type") ? attr["type"].get<int32_t>() : 0;
                    if (attr_name == "strides" && attr_type == ATTR_TYPE_INTS) {
                        AppendIntsFromAttr(attr, tbeAttr.strides);
                    } else if (attr_name == "pads" && attr_type == ATTR_TYPE_INTS) {
                        AppendIntsFromAttr(attr, tbeAttr.pads);
                    } else if (attr_name == "dilations" && attr_type == ATTR_TYPE_INTS) {
                        AppendIntsFromAttr(attr, tbeAttr.dilations);
                    } else if (attr_name == "groups" && attr_type == ATTR_TYPE_INT) {
                        // proto3 序列化会省略值为 0 的 "i" 字段，此时属性实际值为 0，不回落默认值
                        tbeAttr.groups =
                            static_cast<int>(attr.contains("i") ? attr["i"].get<int64_t>() : 0);
                    } else if (attr_name == "Y_scale" && attr_type == ATTR_TYPE_FLOAT) {
                        if (GetFloatFromAttr(attr, attr_name, op_dest, tbeAttr.Y_scale) != SUCCESS) {
                            return FAILED;
                        }
                    } else if (attr_name == "Y_zero_point" && attr_type == ATTR_TYPE_INT) {
                        tbeAttr.Y_zero_point = attr.contains("i") ? attr["i"].get<int64_t>() : 0;
                    } else if (attr_name.find("scale") != std::string::npos) {
                        // 迁移前该分支不校验 type，取 attr.f()（缺 "f" 字段时为 0.0）
                        float scale_value = 0.0f;
                        if (GetFloatFromAttr(attr, attr_name, op_dest, scale_value) != SUCCESS) {
                            return FAILED;
                        }
                        tbeAttr.scale.push_back(scale_value);
                    } else if (attr_name == "order" && attr_type == ATTR_TYPE_STRING) {
                        tbeAttr.order = attr.contains("s") ? attr["s"].get<std::string>() : std::string("");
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

    int temp_num = 1;
    if (tbeAttr.order == "NCHW") {
        tbeAttr.strides.insert(tbeAttr.strides.begin(), INSERT_INDEX, temp_num);
        tbeAttr.dilations.insert(tbeAttr.dilations.begin(), INSERT_INDEX, temp_num);
    } else if (tbeAttr.order == "NHWC") {
        tbeAttr.strides.insert(tbeAttr.strides.begin(), temp_num);
        tbeAttr.strides.insert(tbeAttr.strides.end(), temp_num);
        tbeAttr.dilations.insert(tbeAttr.dilations.begin(), temp_num);
        tbeAttr.dilations.insert(tbeAttr.dilations.end(), temp_num);
    } else {
        OP_LOGW("Int8Conv", "get attr order foramt is failed.");
    }

    return SUCCESS;
}

static Status ParseParamsInt8Conv(const ge::Operator& op_src, ge::Operator& op_dest)
{
    op_dest.DynamicInputRegister("x", 3);
    op_dest.DynamicOutputRegister("output", 1);
    op_dest.SetAttr("original_type", "ai.onnx::11::Int8Conv");

    OnnxInt8ConvInfo Int8ConvAttr;
    if (SetInt8ConvInfo(op_src, op_dest, Int8ConvAttr) != SUCCESS) {
        OP_LOGE("Int8Conv", "set attr to operator failed");
        return FAILED;
    }

    // 迁移前取 node->name()，解耦后取 op_src 的算子名
    op_dest.SetAttr("name", GetOpName(op_src));
    op_dest.SetAttr("strides", Int8ConvAttr.strides);
    op_dest.SetAttr("pads", Int8ConvAttr.pads);
    op_dest.SetAttr("dilations", Int8ConvAttr.dilations);
    op_dest.SetAttr("groups", Int8ConvAttr.groups);
    op_dest.SetAttr("Y_scale", Int8ConvAttr.Y_scale);
    op_dest.SetAttr("Y_zero_point", Int8ConvAttr.Y_zero_point);
    op_dest.SetAttr("scale", Int8ConvAttr.scale[SCALE_INDEX]);
    op_dest.SetAttr("order", Int8ConvAttr.order);
    return SUCCESS;
}

static Status ParseOpToGraphInt8Conv(const ge::Operator& op, Graph& graph)
{
    std::string ori_name;
    if (op.GetAttr("name", ori_name) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get name from op failed.");
        return FAILED;
    }

    auto data0 = op::Data(ori_name + "_data0").set_attr_index(0);
    auto data1 = op::Data(ori_name + "_data1").set_attr_index(1);
    auto data2 = op::Data(ori_name + "_data2").set_attr_index(2);

    std::vector<int64_t> strides = {};
    if (op.GetAttr("strides", strides) != SUCCESS) {
        OP_LOGE("Int8Conv", "get strides from op failed");
        return FAILED;
    }
    std::vector<int64_t> pads = {};
    if (op.GetAttr("pads", pads) != SUCCESS) {
        OP_LOGE("Int8Conv", "get pads from op failed");
        return FAILED;
    }
    std::vector<int64_t> dilations = {};
    if (op.GetAttr("dilations", dilations) != SUCCESS) {
        OP_LOGE("Int8Conv", "get dilations from op failed");
        return FAILED;
    }
    int groups = 1;
    if (op.GetAttr("groups", groups) != SUCCESS) {
        OP_LOGE("Int8Conv", "get groups from op failed");
        return FAILED;
    }
    float Y_scale = 0.0;
    if (op.GetAttr("Y_scale", Y_scale) != SUCCESS) {
        OP_LOGE("Int8Conv", "get Y_scale from op failed");
        return FAILED;
    }
    int64_t Y_zero_point = 0;
    if (op.GetAttr("Y_zero_point", Y_zero_point) != SUCCESS) {
        OP_LOGE("Int8Conv", "get Y_zero_point from op failed");
        return FAILED;
    }
    float scale = 0.0;
    if (op.GetAttr("scale", scale) != SUCCESS) {
        OP_LOGE("Int8Conv", "get scale from op failed");
        return FAILED;
    }
    std::string order = "";
    if (op.GetAttr("order", order) != SUCCESS) {
        OP_LOGE("Int8Conv", "get order from op failed");
        return FAILED;
    }

    ge::Format filter_format = ge::FORMAT_NCHW;
    if (order == "NHWC") {
        filter_format = ge::FORMAT_NHWC;
    }
    std::map<std::string, ge::Format> kvmap = {{"NCHW", ge::FORMAT_NCHW}, {"NHWC", ge::FORMAT_NHWC}};
    auto order_map = kvmap.find(order);
    if (order_map == kvmap.end()) {
        OP_LOGE("Int8Conv", "only support NCHW/NHWC, but got %s", order.c_str());
        return FAILED;
    }

    auto conv = op::Conv2D(ori_name + "_Conv2D")
                    .set_input_x(data0)
                    .set_input_filter(data1)
                    .set_input_bias(data2)
                    .set_attr_strides(strides)
                    .set_attr_pads(pads)
                    .set_attr_dilations(dilations)
                    .set_attr_groups(groups)
                    .set_attr_data_format(order);

    auto ret_x = ChangeFormatFromOnnx(conv, 0, order_map->second, true);
    if (ret_x != ge::GRAPH_SUCCESS) {
        OP_LOGE("Int8Conv", "update x format failed.");
        return FAILED;
    }
    auto ret_w = ChangeFormatFromOnnx(conv, 1, filter_format, true);
    if (ret_w != ge::GRAPH_SUCCESS) {
        OP_LOGE("Int8Conv", "update filter format failed.");
        return FAILED;
    }
    auto ret_y = ChangeFormatFromOnnx(conv, 0, order_map->second, false);
    if (ret_y != ge::GRAPH_SUCCESS) {
        OP_LOGE("Int8Conv", "update output format failed.");
        return FAILED;
    }

    ge::Tensor scalar_const_data_deq = CreateScalar(scale, ge::DT_FLOAT16);
    auto data_deq = op::Const(ori_name + "_data_deq").set_attr_value(scalar_const_data_deq);
    auto ascendD = op::AscendDequant(ori_name + "_AscendDequant")
                       .set_input_x(conv)
                       .set_input_deq_scale(data_deq)
                       .set_attr_dtype(1);
    auto ret_deq_x = ChangeFormatFromOnnx(ascendD, 0, order_map->second, true);
    if (ret_deq_x != ge::GRAPH_SUCCESS) {
        OP_LOGE("Intconv8", "update intput x format failed");
        return FAILED;
    }
    auto ret_deq = ChangeFormatFromOnnx(ascendD, 1, order_map->second, true);
    if (ret_deq != ge::GRAPH_SUCCESS) {
        OP_LOGE("Intconv8", "update intput deq format failed");
        return FAILED;
    }
    auto ret_deq_y = ChangeFormatFromOnnx(ascendD, 0, order_map->second, false);
    if (ret_deq_y != ge::GRAPH_SUCCESS) {
        OP_LOGE("Intconv8", "update output y format failed");
        return FAILED;
    }

    float offset = Y_zero_point;
    auto ascendQ = op::AscendQuant(ori_name + "_AscendQuant")
                       .set_input_x(ascendD)
                       .set_attr_scale(Y_scale)
                       .set_attr_offset(offset);
    auto ret_quant_x = ChangeFormatFromOnnx(ascendQ, 0, order_map->second, true);
    if (ret_quant_x != ge::GRAPH_SUCCESS) {
        OP_LOGE("Intconv8", "update intput x format failed");
        return FAILED;
    }
    auto ret_quant_y = ChangeFormatFromOnnx(ascendQ, 0, ge::FORMAT_NC1HWC0, false);
    if (ret_quant_y != ge::GRAPH_SUCCESS) {
        OP_LOGE("Intconv8", "update output y format failed");
        return FAILED;
    }

    std::vector<ge::Operator> inputs{data0, data1, data2};
    std::vector<std::pair<ge::Operator, std::vector<size_t> > > outputs;
    outputs.emplace_back(ascendQ, std::vector<std::size_t>{0});
    graph.SetInputs(inputs).SetOutputs(outputs);
    return SUCCESS;
}

REGISTER_CUSTOM_OP("PartitionedCall")
    .FrameworkType(ONNX)
    .OriginOpType({"ai.onnx::8::Int8Conv", "ai.onnx::9::Int8Conv", "ai.onnx::10::Int8Conv", "ai.onnx::11::Int8Conv",
                   "ai.onnx::12::Int8Conv", "ai.onnx::13::Int8Conv", "ai.onnx::14::Int8Conv", "ai.onnx::15::Int8Conv",
                   "ai.onnx::16::Int8Conv"})
    .ParseParamsByOperatorFn(ParseParamsInt8Conv)
    .ParseOpToGraphFn(ParseOpToGraphInt8Conv)
    .ImplyType(ImplyType::TVM);
} // namespace domi
