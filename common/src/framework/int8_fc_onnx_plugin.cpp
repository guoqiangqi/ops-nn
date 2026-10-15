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
#include "nn_onnx_plugin_util.h"

using namespace std;
using namespace ge;
using ge::Operator;
namespace domi {
using json = nlohmann::json;

// 对应迁移前 ge::onnx::AttributeProto 的 type 取值
static constexpr int32_t ATTR_TYPE_FLOAT = 1;
static constexpr int32_t ATTR_TYPE_INT = 2;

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

static Status ParseParamsInt8Fc(const ge::Operator& op_src, ge::Operator& op_dest)
{
    std::map<string, float> scale_map;
    std::map<string, int> offset_map;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                // 迁移前逐条扫描全部属性、无 break：同名属性入 std::map 时后者覆盖前者；
                // 属性 type 与算子声明不符时按缺失处理
                for (json& attr : attrs["attribute"]) {
                    if (!attr.is_object()) {
                        continue;
                    }
                    const std::string attr_name = attr.value("name", "");
                    const int32_t attr_type = attr.contains("type") ? attr["type"].get<int32_t>() : 0;
                    if (attr_name.find("scale") != std::string::npos && attr_type == ATTR_TYPE_FLOAT) {
                        // GE 序列化 float 属性时会省略值为 0 的 "f" 字段，此时取值为 0，不回落默认值
                        float scale_value = 0.0f;
                        if (attr.contains("f")) {
                            std::string scale_str = attr["f"];
                            if (!StrToFloat(scale_str, scale_value)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid scale value: %s",
                                        scale_str.c_str());
                                return FAILED;
                            }
                        }
                        scale_map[attr_name] = scale_value;
                    } else if (attr_name.find("zero_point") != std::string::npos &&
                               attr_type == ATTR_TYPE_INT) {
                        // 同 scale：属性在而 "i" 键缺省时取值为 0
                        offset_map[attr_name] =
                            static_cast<int>(attr.contains("i") ? attr["i"].get<int64_t>() : 0);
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

    // 迁移前取 node->input_size()/node->output_size()，解耦后取 op_src 的输入/输出个数
    int op_input_size = static_cast<int>(GetOnnxInputCount(op_src));
    int op_output_size = static_cast<int>(GetOnnxOutputCount(op_src));
    op_dest.DynamicInputRegister("x", op_input_size);
    op_dest.DynamicOutputRegister("y", op_output_size);

    op_dest.SetAttr("original_type", "ai.onnx::11::Int8FC");

    op_dest.SetAttr("num_input", op_input_size);
    op_dest.SetAttr("num_output", op_output_size);

    // 迁移前取 node->name()，解耦后取 op_src 的算子名
    op_dest.SetAttr("name", GetOpName(op_src));

    unsigned int s_conter = 0;
    for (auto iter = scale_map.begin(); iter != scale_map.end(); ++iter) {
        if (s_conter == 3) {
            op_dest.SetAttr("ascend_dequant_scale", iter->second);
        } else if (s_conter == 0) {
            op_dest.SetAttr("ascend_quant_scale", iter->second);
        }
        ++s_conter;
    }

    unsigned int o_counter = 0;
    for (auto iter = offset_map.begin(); iter != offset_map.end(); ++iter) {
        if (o_counter == 3) {
            if (iter->second != 0) {
                OP_LOGW("Int8Fc", "The offset of operator AscendDequant in NPU must 0.");
            }
            op_dest.SetAttr("ascend_dequant_offset", 0);
        } else if (o_counter == 0) {
            op_dest.SetAttr("ascend_quant_offset", static_cast<float>(iter->second));
        }
        ++o_counter;
    }

    return SUCCESS;
}

static Status ParseOpToGraphInt8Fc(const ge::Operator& op, Graph& graph)
{
    std::string ori_name;
    if (op.GetAttr("name", ori_name) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get name from op failed.");
        return FAILED;
    }

    float quant_scale = 1.0;
    float quant_offset = 0.0;
    float deq_scale = 1.0;
    int input_size = 2;
    int output_size = 1;
    op.GetAttr("num_input", input_size);
    op.GetAttr("num_output", output_size);
    op.GetAttr("ascend_quant_scale", quant_scale);
    op.GetAttr("ascend_quant_offset", quant_offset);
    op.GetAttr("ascend_dequant_scale", deq_scale);

    std::vector<ge::Operator> inputs;
    ge::Operator fc_op;
    if (input_size == 2) {
        auto data1 = op::Data(ori_name + "_data1").set_attr_index(0);
        auto data2 = op::Data(ori_name + "_data2").set_attr_index(1);
        fc_op = op::FullyConnection(ori_name + "_Int8FcFullyconnection")
                    .set_input_x(data1)
                    .set_input_w(data2)
                    .set_attr_num_output(output_size)
                    .set_attr_transpose(false);
        inputs = {data1, data2};
    } else if (input_size == 3) {
        auto data1 = op::Data(ori_name + "_data1").set_attr_index(0);
        auto data2 = op::Data(ori_name + "_data2").set_attr_index(1);
        auto data3 = op::Data(ori_name + "_data3").set_attr_index(2);
        fc_op = op::FullyConnection(ori_name + "_Int8FcFullyconnection")
                    .set_input_x(data1)
                    .set_input_w(data2)
                    .set_input_b(data3)
                    .set_attr_num_output(output_size)
                    .set_attr_transpose(false);
        inputs = {data1, data2, data3};
    } else {
        OP_LOGE("ParseParamsInt8Fc", "Numbers of input cannot be parsered.");
        return FAILED;
    }

    ge::Tensor scalar_const_deq_scale = CreateScalar(deq_scale, ge::DT_FLOAT16, ge::FORMAT_NC1HWC0);
    auto const_op = op::Const(ori_name + "_deq_scale").set_attr_value(scalar_const_deq_scale);
    auto ascend_deq = op::AscendDequant("Int8FcAscendDequant")
                          .set_input_x(fc_op)
                          .set_input_deq_scale(const_op)
                          .set_attr_sqrt_mode(false)
                          .set_attr_relu_flag(false)
                          .set_attr_dtype(DT_FLOAT16);

    auto ascend_quant = op::AscendQuant(ori_name + "_Int8FcAscendQuant")
                            .set_input_x(ascend_deq)
                            .set_attr_scale(quant_scale)
                            .set_attr_offset(quant_offset)
                            .set_attr_sqrt_mode(false)
                            .set_attr_round_mode("Round");

    uint32_t output_idx = 0U;
    // 未挂接输出描述时（如裸 Operator）无可改写的描述，跳过
    if (static_cast<size_t>(output_idx) >= ascend_quant.GetOutputsSize()) {
        OP_LOGW("Int8FC", "quant op has no output desc, skip update output format.");
    } else {
        ge::TensorDesc tensor = ascend_quant.GetOutputDesc(output_idx);
        tensor.SetOriginFormat(ge::FORMAT_NCHW);
        tensor.SetFormat(ge::FORMAT_NCHW);
        auto ret_y = ascend_quant.UpdateOutputDesc(output_idx, tensor);
        if (ret_y != ge::GRAPH_SUCCESS) {
            OP_LOGE("Int8FC", "update quant output format failed.");
            return FAILED;
        }
    }
    std::vector<std::pair<ge::Operator, std::vector<size_t>>> output_indexs;

    output_indexs.emplace_back(ascend_quant, std::vector<size_t>{0});
    graph.SetInputs(inputs).SetOutputs(output_indexs);
    return SUCCESS;
}

REGISTER_CUSTOM_OP("PartitionedCall")
    .FrameworkType(ONNX)
    .OriginOpType({"ai.onnx::8::Int8FC", "ai.onnx::9::Int8FC", "ai.onnx::10::Int8FC", "ai.onnx::11::Int8FC",
                   "ai.onnx::12::Int8FC", "ai.onnx::13::Int8FC", "ai.onnx::14::Int8FC", "ai.onnx::15::Int8FC",
                   "ai.onnx::16::Int8FC"})
    .ParseParamsByOperatorFn(ParseParamsInt8Fc)
    .ParseOpToGraphFn(ParseOpToGraphInt8Fc)
    .ImplyType(ImplyType::TVM);
} // namespace domi
