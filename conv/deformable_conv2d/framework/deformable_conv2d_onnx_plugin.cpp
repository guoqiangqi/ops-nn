/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>
#include <vector>

#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "graph/graph.h"
#include "stub_ops.h"
#include "nlohmann/json.hpp"
#include "op_nn_proto_extend.h"
#include "nn_onnx_plugin_util.h"

using namespace ge;

namespace domi {
using json = nlohmann::json;

static const int OFFSET_INPUT_INDEX = 2;
// 对应迁移前 ge::onnx::AttributeProto 的 type 取值
static const int32_t ATTR_TYPE_INT = 2;
static const int32_t ATTR_TYPE_STRING = 3;
static const int32_t ATTR_TYPE_INTS = 7;

// 解耦 protobuf 后内联原 onnx_common.h 中的 CreateScalar（ParseOpToGraph 构造输出标量常量使用）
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
        // op 未挂接该位置的输出描述时（如 UT 中的裸 Operator）无可改写的描述，跳过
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

// GE 序列化 ints 属性时会省略空列表的 "ints" 字段，此时等价于空列表
static std::vector<int64_t> GetIntsFromAttr(const json& attr)
{
    std::vector<int64_t> attr_ints;
    if (attr.contains("ints") && attr["ints"].is_array()) {
        for (const json& value : attr["ints"]) {
            attr_ints.push_back(value.get<int64_t>());
        }
    }
    return attr_ints;
}

static Status ParseParamsNPUDeformableConv2D(const ge::Operator& op_src, ge::Operator& op_dest)
{
    // 迁移前取 node->input_size() / node->output_size()，解耦后取 op_src 已挂载的输入/输出个数
    int op_input_size = static_cast<int>(GetOnnxInputCount(op_src));
    int op_output_size = static_cast<int>(GetOnnxOutputCount(op_src));
    op_dest.DynamicInputRegister("x", op_input_size);
    op_dest.DynamicOutputRegister("y", op_output_size);

    op_dest.SetAttr("original_type", "npu::1::NPUDeformableConv2d");

    // 3.set attr if needed
    std::vector<int32_t> strides = {};
    std::vector<int32_t> pads = {};
    std::vector<int32_t> dilations = {1, 1, 1, 1};
    std::string data_format = "NHWC";
    int deformable_groups = 1;
    int groups = 1;
    bool modulated = true;
    bool set_strides = false;
    bool set_pads = false;

    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                // 迁移前为逐条扫描的顺序 if 链、无 break：strides/paddings 同名重复时累加，
                // dilations 同名重复时先清空故后者生效
                for (json& attr : attrs["attribute"]) {
                    const std::string attr_name = attr.value("name", "");
                    // 迁移前的 attr.type() 校验，类型与声明不符时按缺失处理
                    const int32_t attr_type = attr.contains("type") ? attr["type"].get<int32_t>() : 0;
                    if (attr_name == "strides" && attr_type == ATTR_TYPE_INTS) {
                        for (const int64_t value : GetIntsFromAttr(attr)) {
                            strides.push_back(static_cast<int32_t>(value));
                        }
                        set_strides = true;
                    } else if (attr_name == "paddings" && attr_type == ATTR_TYPE_INTS) {
                        for (const int64_t value : GetIntsFromAttr(attr)) {
                            pads.push_back(static_cast<int32_t>(value));
                        }
                        set_pads = true;
                    } else if (attr_name == "dilations" && attr_type == ATTR_TYPE_INTS) {
                        dilations.clear();
                        for (const int64_t value : GetIntsFromAttr(attr)) {
                            dilations.push_back(static_cast<int32_t>(value));
                        }
                    } else if (attr_name == "data_format" && attr_type == ATTR_TYPE_STRING) {
                        // GE 序列化会省略值为空的 "s" 字段，此时属性实际值为空字符串
                        data_format = attr.contains("s") ? attr["s"].get<std::string>() : std::string("");
                    } else if (attr_name == "deformable_groups" && attr_type == ATTR_TYPE_INT) {
                        // proto3 序列化会省略值为 0 的 "i" 字段，此时属性实际值为 0，不回落默认值
                        deformable_groups = static_cast<int>(attr.contains("i") ? attr["i"].get<int64_t>() : 0);
                    } else if (attr_name == "groups" && attr_type == ATTR_TYPE_INT) {
                        groups = static_cast<int>(attr.contains("i") ? attr["i"].get<int64_t>() : 0);
                    } else if (attr_name == "modulated" && attr_type == ATTR_TYPE_INT) {
                        modulated = (attr.contains("i") ? attr["i"].get<int64_t>() : 0) != 0;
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
    if (set_strides) {
        op_dest.SetAttr("strides", strides);
    } else {
        OP_LOGE("DeformableConv2D", "onnx DeformableConv2D op has no strides attr.");
        return FAILED;
    }
    if (set_pads) {
        op_dest.SetAttr("pads", pads);
    } else {
        OP_LOGE("DeformableConv2D", "onnx DeformableConv2D op has no pads attr.");
        return FAILED;
    }

    // 迁移前取 node->name()，解耦后取 op_src 的算子名
    op_dest.SetAttr("name", GetOpName(op_src));
    op_dest.SetAttr("dilations", dilations);
    op_dest.SetAttr("groups", groups);
    op_dest.SetAttr("data_format", data_format);
    op_dest.SetAttr("deformable_groups", deformable_groups);
    op_dest.SetAttr("modulated", modulated);
    return SUCCESS;
}

static Status ParseOpToGraphDeformableConv2D(const ge::Operator& op, ge::Graph& graph)
{
    std::string ori_name;
    if (op.GetAttr("name", ori_name) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get name from op failed.");
        return FAILED;
    }
    std::vector<int64_t> strides = {};
    std::vector<int64_t> pads = {};
    std::vector<int64_t> dilations = {1, 1, 1, 1};
    std::vector<int64_t> set_dilations = {};
    std::string data_format = "NHWC";
    int deformable_groups = 1;
    int groups = 1;
    bool modulated = true;

    if (op.GetAttr("strides", strides) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get strides from op failed");
        return FAILED;
    }
    if (op.GetAttr("pads", pads) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get pads from op failed");
        return FAILED;
    }
    if (op.GetAttr("dilations", set_dilations) == SUCCESS) {
        op.GetAttr("dilations", dilations);
    }

    op.GetAttr("groups", groups);
    op.GetAttr("data_format", data_format);
    op.GetAttr("deformable_groups", deformable_groups);
    op.GetAttr("modulated", modulated);

    auto data0 = ge::op::Data((ori_name + "_data0").c_str()).set_attr_index(0);
    auto identity_0 = ge::op::Identity((ori_name + "_identity_0").c_str()).set_input_x(data0);
    auto data1 = ge::op::Data((ori_name + "_data1").c_str()).set_attr_index(1);
    auto identity_1 = ge::op::Identity((ori_name + "_identity_1").c_str()).set_input_x(data1);
    auto data2 = ge::op::Data((ori_name + "_data2").c_str()).set_attr_index(2);
    auto identity_2 = ge::op::Identity((ori_name + "_identity_2").c_str()).set_input_x(data2);
    auto data3 = ge::op::Data((ori_name + "_data3").c_str()).set_attr_index(3);
    auto identity_3 = ge::op::Identity((ori_name + "_identity_3").c_str()).set_input_x(data3);

    auto DeformableConv2D = ge::op::DeformableConv2D((ori_name + "DeformableConv2D").c_str())
                                .set_input_x(identity_0)
                                .set_input_filter(identity_1)
                                .set_input_offsets(identity_2)
                                .set_input_bias(identity_3)
                                .set_attr_strides(strides)
                                .set_attr_pads(pads)
                                .set_attr_dilations(dilations)
                                .set_attr_groups(groups)
                                .set_attr_data_format(data_format)
                                .set_attr_deformable_groups(deformable_groups)
                                .set_attr_modulated(modulated);
    if (ChangeFormatFromOnnx(DeformableConv2D, 0, ge::FORMAT_NCHW, true) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "update input format failed.");
        return FAILED;
    }
    if (ChangeFormatFromOnnx(DeformableConv2D, 1, ge::FORMAT_NCHW, true) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "update weight format failed.");
        return FAILED;
    }
    if (ChangeFormatFromOnnx(DeformableConv2D, OFFSET_INPUT_INDEX, ge::FORMAT_NCHW, true) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "update offset format failed.");
        return FAILED;
    }
    if (ChangeFormatFromOnnx(DeformableConv2D, 0, ge::FORMAT_NCHW, false) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "update output format failed.");
        return FAILED;
    }

    std::vector<ge::Operator> inputs{data0, data1, data2, data3};
    std::vector<std::pair<ge::Operator, std::vector<size_t>>> outputs;
    outputs.emplace_back(DeformableConv2D, std::vector<std::size_t>{0});
    float output_data = 0.0;
    ge::Tensor scalar_zero = CreateScalar(output_data, ge::DT_FLOAT);
    auto data_output = ge::op::Const((ori_name + "_output2").c_str()).set_attr_value(scalar_zero);
    outputs.emplace_back(data_output, std::vector<std::size_t>{0});
    graph.SetInputs(inputs).SetOutputs(outputs);

    return SUCCESS;
}

// register DeformableConv2D op info to GE
REGISTER_CUSTOM_OP("PartitionedCall")
    .FrameworkType(ONNX)
    .OriginOpType(
        {ge::AscendString("npu::1::NPUDeformableConv2d"), ge::AscendString("ai.onnx::9::NPUDeformableConv2d"),
         ge::AscendString("ai.onnx::10::NPUDeformableConv2d"), ge::AscendString("ai.onnx::11::NPUDeformableConv2d"),
         ge::AscendString("ai.onnx::12::NPUDeformableConv2d"), ge::AscendString("ai.onnx::13::NPUDeformableConv2d"),
         ge::AscendString("ai.onnx::14::NPUDeformableConv2d"), ge::AscendString("ai.onnx::15::NPUDeformableConv2d"),
         ge::AscendString("ai.onnx::16::NPUDeformableConv2d")})
    .ParseParamsByOperatorFn(ParseParamsNPUDeformableConv2D)
    .ParseOpToGraphFn(ParseOpToGraphDeformableConv2D)
    .ImplyType(ImplyType::TVM);
} // namespace domi
