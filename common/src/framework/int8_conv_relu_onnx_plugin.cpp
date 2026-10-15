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
#include "activation/relu/op_graph/relu_proto.h"
#include "conv/conv2d/op_graph/conv2d_proto.h"
#include "nn_onnx_plugin_util.h"

namespace {
constexpr int X_INDEX = 0;
constexpr int FILTER_INDEX = 1;
constexpr int BIAS_INDEX = 2;
} // namespace

namespace domi {

using namespace ge;
using json = nlohmann::json;

static const int INPUT_4D = 4;
static const int INPUT_NUM_2 = 2;
static const int INPUT_NUM_3 = 3;
// 对应迁移前 ge::onnx::AttributeProto 的 type 取值
static const int32_t ATTR_TYPE_FLOAT = 1;
static const int32_t ATTR_TYPE_INT = 2;
static const int32_t ATTR_TYPE_STRING = 3;
static const int32_t ATTR_TYPE_INTS = 7;

struct Int8ConvAttr {
    std::vector<int64_t> dilations;
    std::vector<int64_t> strides;
    std::vector<int64_t> kernels;
    std::vector<int64_t> pads;
    float ascend_dequant_scale;
    int ascend_dequant_offset;
    float ascend_quant_scale;
    int ascend_quant_offset;
    int groups;
    std::string data_format;
    int dim_size;
    int input_num;
};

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

static Status SetAttrToInt8Op(const ge::Operator& op_src, ge::Operator& op)
{
    std::vector<int32_t> strides_list;
    std::vector<int32_t> dilations_list;
    std::vector<int32_t> pad_list;
    std::vector<int32_t> kernel_list;
    std::map<std::string, float> scale_map;
    std::map<std::string, int> offset_map;

    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                // 迁移前为逐条扫描的顺序 if/else 链、无 break：列表类属性重复出现时元素依次追加，
                // 属性 type 与声明不符时按缺失处理
                for (json& attr : attrs["attribute"]) {
                    if (!attr.is_object()) {
                        continue;
                    }
                    const std::string attr_name = attr.value("name", "");
                    // 迁移前的 attr.type() 校验，type 缺省(0)/不符时按缺失处理
                    const int32_t attr_type = attr.contains("type") ? attr["type"].get<int32_t>() : 0;
                    if (attr_name == "strides" && attr_type == ATTR_TYPE_INTS) {
                        for (const int64_t value : GetIntsFromAttr(attr)) {
                            strides_list.push_back(static_cast<int32_t>(value));
                        }
                        op.SetAttr("strides", strides_list);
                    } else if (attr_name == "dilations" && attr_type == ATTR_TYPE_INTS) {
                        for (const int64_t value : GetIntsFromAttr(attr)) {
                            dilations_list.push_back(static_cast<int32_t>(value));
                        }
                        op.SetAttr("dilations", dilations_list);
                    } else if (attr_name == "pads" && attr_type == ATTR_TYPE_INTS) {
                        const std::vector<int64_t> attr_ints = GetIntsFromAttr(attr);
                        const unsigned int len = static_cast<unsigned int>(attr_ints.size());
                        if (len & 1) {
                            OP_LOGE("Int8ConvRelu", "The value lenth of pads is odd, transform failed.");
                            return FAILED;
                        }
                        for (unsigned int i = 0; i < len / 2; i++) {
                            pad_list.push_back(static_cast<int32_t>(attr_ints[i]));
                            pad_list.push_back(static_cast<int32_t>(attr_ints[i + len / 2]));
                        }
                        op.SetAttr("pads", pad_list);
                    } else if (attr_name == "group" && attr_type == ATTR_TYPE_INT) {
                        // proto3 序列化会省略值为 0 的 "i" 字段，此时属性实际值为 0，不回落默认值
                        op.SetAttr("groups", attr.contains("i") ? attr["i"].get<int64_t>() : 0);
                    } else if (attr_name == "kernels" && attr_type == ATTR_TYPE_INTS) {
                        for (const int64_t value : GetIntsFromAttr(attr)) {
                            kernel_list.push_back(static_cast<int32_t>(value));
                        }
                        op.SetAttr("kernels", kernel_list);
                    } else if (attr_name == "order" && attr_type == ATTR_TYPE_STRING) {
                        // GE 序列化会省略值为空的 "s" 字段，此时属性实际值为空字符串
                        op.SetAttr("data_format",
                                   attr.contains("s") ? attr["s"].get<std::string>() : std::string(""));
                    } else if (attr_name.find("scale") != std::string::npos && attr_type == ATTR_TYPE_FLOAT) {
                        // GE 序列化 float 属性时会省略值为 0 的 "f" 字段，此时取值为 0，不回落默认值
                        float scale_value = 0.0f;
                        if (attr.contains("f")) {
                            std::string scale_str = attr["f"];
                            if (!StrToFloat(scale_str, scale_value)) {
                                OP_LOGE(GetOpName(op).c_str(), "invalid scale value: %s", scale_str.c_str());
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
            OP_LOGE(GetOpName(op).c_str(), "JSON parse error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE(GetOpName(op).c_str(), "get unknown exception, please check compile info json.");
            return FAILED;
        }
    }

    if (scale_map.size() < 4) {
        OP_LOGW("Int8ConvRelu", "The number of scales is less then 4.");
    }
    unsigned int s_conter = 0;
    for (auto iter = scale_map.begin(); iter != scale_map.end(); ++iter) {
        if (s_conter == 3) {
            op.SetAttr("ascend_dequant_scale", iter->second);
        } else if (s_conter == 0) {
            op.SetAttr("ascend_quant_scale", iter->second);
        }
        ++s_conter;
    }
    if (offset_map.size() < 4) {
        OP_LOGW("Int8ConvRelu", "The number of offset is less then 4.");
    }
    unsigned int o_counter = 0;
    for (auto iter = offset_map.begin(); iter != offset_map.end(); ++iter) {
        if (o_counter == 3) {
            if (iter->second != 0) {
                OP_LOGW("Int8ConvRelu", "The offset of operator AscendDequant in NPU must 0.");
            }
            op.SetAttr("ascend_dequant_offset", 0);
        } else if (o_counter == 0) {
            op.SetAttr("ascend_quant_offset", static_cast<float>(iter->second));
        }
        ++o_counter;
    }
    int dim_size = 4;
    op.SetAttr("dim_size", dim_size);

    return SUCCESS;
}

static Status ChangeInt8Format(ge::Operator& op, const size_t idx, ge::Format& format, bool is_input)
{
    if (is_input) {
        // 未挂接该位置的输入描述时（如 UT 中的裸 Operator）无可改写的描述，跳过
        if (idx >= op.GetInputsSize()) {
            return SUCCESS;
        }
        ge::TensorDesc org_tensor = op.GetInputDesc(idx);
        org_tensor.SetOriginFormat(format);
        org_tensor.SetFormat(format);
        auto ret = op.UpdateInputDesc(idx, org_tensor);
        if (ret != ge::GRAPH_SUCCESS) {
            OP_LOGE("Int8ConvRelu", "change input of idx %zu format failed.", idx);
            return FAILED;
        }
    } else {
        // 未挂接该位置的输出描述时（如 UT 中的裸 Operator）无可改写的描述，跳过
        if (idx >= op.GetOutputsSize()) {
            return SUCCESS;
        }
        ge::TensorDesc org_tensor_y = op.GetOutputDesc(idx);
        org_tensor_y.SetOriginFormat(format);
        org_tensor_y.SetFormat(format);
        auto ret_y = op.UpdateOutputDesc(idx, org_tensor_y);
        if (ret_y != ge::GRAPH_SUCCESS) {
            OP_LOGE("Int8ConvRelu", "change output of idx %zu format failed.", idx);
            return FAILED;
        }
    }
    return SUCCESS;
}

static Status ParseParamsInt8ConvRelu(const ge::Operator& op_src, ge::Operator& op)
{
    // 迁移前取 node->name()，解耦后取 op_src 的算子名
    op.SetAttr("name", GetOpName(op_src));
    // 迁移前取 node->input_size()，解耦后优先读 ONNX 声明的输入个数（input 属性列表），取不到时回退描述符计数
    int n = static_cast<int>(GetOnnxInputCount(op_src));
    op.SetAttr("input_num", n);
    op.DynamicInputRegister("args", n);
    op.DynamicOutputRegister("output", 1);
    op.SetAttr("original_type", "ai.onnx::11::Int8ConvRelu");

    if (SetAttrToInt8Op(op_src, op) != SUCCESS) {
        OP_LOGE("Int8ConvRelu", "set attr to operator failed");
        return FAILED;
    }

    return SUCCESS;
}

static Status SetInt8Format(ge::Operator& op, const int& dims, ge::Format& format)
{
    size_t input_num = op.GetInputsSize();
    std::string op_name = GetOpName(op);
    if (dims == INPUT_4D) {
        for (size_t i = 0; i < input_num; ++i) {
            auto ret_x = ChangeInt8Format(op, i, format, true);
            if (ret_x != ge::GRAPH_SUCCESS) {
                OP_LOGE("Int8ConvRelu", "update %s input format failed.", op_name.c_str());
                return FAILED;
            }
        }
        auto ret_y = ChangeInt8Format(op, 0, format, false);
        if (ret_y != ge::GRAPH_SUCCESS) {
            OP_LOGE("Int8ConvRelu", "update %s output format failed.", op_name.c_str());
            return FAILED;
        }
    } else {
        OP_LOGE("Int8ConvRelu", "The input tensor is not 4D, set format failed.");
        return FAILED;
    }
    return SUCCESS;
}

static Status GetInt8ConvAttr(const ge::Operator& op, Int8ConvAttr& convAttr)
{
    auto ret_strides = op.GetAttr("strides", convAttr.strides);
    auto ret_pads = op.GetAttr("pads", convAttr.pads);
    auto ret_dilations = op.GetAttr("dilations", convAttr.dilations);
    auto ret_kernels = op.GetAttr("kernels", convAttr.kernels);

    if (ret_strides != SUCCESS && ret_pads != SUCCESS && ret_dilations != SUCCESS && ret_kernels != SUCCESS) {
        OP_LOGW("Int8ConvRelu",
                "get attr of kernels from op failed, data of filter is missing,please set it obviously.");
    }
    if (op.GetAttr("dim_size", convAttr.dim_size) != SUCCESS) {
        OP_LOGE("Int8ConvRelu", "get dim size from op failed");
        return FAILED;
    }
    if (op.GetAttr("input_num", convAttr.input_num) != SUCCESS) {
        OP_LOGE("Int8ConvRelu", "get number of input from op failed");
        return FAILED;
    }
    if (op.GetAttr("groups", convAttr.groups) != SUCCESS)
        convAttr.groups = 1;

    if (op.GetAttr("data_format", convAttr.data_format) != SUCCESS) {
        std::string data_format = "NCHW";
        convAttr.data_format = data_format;
    }

    if (op.GetAttr("ascend_dequant_scale", convAttr.ascend_dequant_scale) != SUCCESS) {
        OP_LOGW("Int8ConvRelu", "get the attr of ascendDequant scale failed.");
    }
    if (op.GetAttr("ascend_dequant_offset", convAttr.ascend_dequant_offset) != SUCCESS) {
        OP_LOGW("Int8ConvRelu", "get the attr of ascendDequant offset failed.");
    }
    if (op.GetAttr("ascend_quant_scale", convAttr.ascend_quant_scale) != SUCCESS) {
        OP_LOGW("Int8ConvRelu", "get the attr of ascendQuant scale failed.");
    }
    if (op.GetAttr("ascend_quant_offset", convAttr.ascend_quant_offset) != SUCCESS) {
        OP_LOGW("Int8ConvRelu", "get the attr of ascendQuant offset failed.");
    }
    unsigned int stride_size = convAttr.strides.size();
    unsigned int dilation_size = convAttr.dilations.size();
    if (stride_size == 2) {
        if (convAttr.data_format.find("C") == 1) {
            convAttr.strides.insert(convAttr.strides.begin(), 1);
            convAttr.strides.insert(convAttr.strides.begin(), 1);
        } else if (convAttr.data_format.find("C") == (convAttr.data_format.size() - 1)) {
            convAttr.strides.insert(convAttr.strides.begin(), 1);
            convAttr.strides.push_back(1);
        } else if (convAttr.data_format.find("C") == std::string::npos) {
            OP_LOGW("Int8ConvRelu", "the format of operater is incorrect.");
        }
    }
    if (dilation_size == 2) {
        if (convAttr.data_format.find("C") == 1) {
            convAttr.dilations.insert(convAttr.dilations.begin(), 1);
            convAttr.dilations.insert(convAttr.dilations.begin(), 1);
        } else if (convAttr.data_format.find("C") == (convAttr.data_format.size() - 1)) {
            convAttr.dilations.insert(convAttr.dilations.begin(), 1);
            convAttr.dilations.push_back(1);
        } else if (convAttr.data_format.find("C") == std::string::npos) {
            OP_LOGW("Int8ConvRelu", "the format of operater is incorrect.");
        }
    }
    std::vector<int64_t> strides_list_default = {1, 1, 1, 1};
    std::vector<int64_t> dilations_list_default = {1, 1, 1, 1};
    std::vector<int64_t> pad_list_default = {0, 0, 0, 0};

    if (convAttr.strides.empty())
        convAttr.strides = strides_list_default;
    if (convAttr.dilations.empty())
        convAttr.dilations = dilations_list_default;
    if (convAttr.pads.empty())
        convAttr.pads = pad_list_default;
    return SUCCESS;
}

static Status ParseOpToGraphInt8ConvRelu(const ge::Operator& op, Graph& graph)
{
    std::string ori_name;
    if (op.GetAttr("name", ori_name) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get name from op failed.");
        return FAILED;
    }

    Int8ConvAttr tbeAttr;
    if (GetInt8ConvAttr(op, tbeAttr) != SUCCESS) {
        OP_LOGE("Int8ConvRelu", "get attr value failed.");
        return FAILED;
    }
    std::map<std::string, ge::Format> format_map = {
        {"NCHW", ge::FORMAT_NCHW}, {"NHWC", ge::FORMAT_NHWC}, {"NCDHW", ge::FORMAT_NCDHW}, {"NDHWC", ge::FORMAT_NDHWC}};
    ge::Operator dataX = op::Data(ori_name + "_dataX").set_attr_index(X_INDEX);
    ge::Operator dataW = op::Data(ori_name + "_dataW").set_attr_index(FILTER_INDEX);
    std::vector<Operator> inputs{dataX, dataW};
    std::vector<std::pair<Operator, std::vector<size_t>>> outputs;
    ge::Operator conv;
    ge::Operator dataB;
    if (tbeAttr.dim_size == INPUT_4D) {
        switch (tbeAttr.input_num) {
            case INPUT_NUM_2:
                conv = op::Conv2D(ori_name + "_Int8ConvReluConv2D")
                           .set_input_x(dataX)
                           .set_input_filter(dataW)
                           .set_attr_strides(tbeAttr.strides)
                           .set_attr_pads(tbeAttr.pads)
                           .set_attr_dilations(tbeAttr.dilations)
                           .set_attr_groups(tbeAttr.groups)
                           .set_attr_data_format(tbeAttr.data_format);
                break;
            case INPUT_NUM_3:
                dataB = op::Data(ori_name + "_dataB").set_attr_index(BIAS_INDEX);
                inputs.push_back(dataB);
                conv = op::Conv2D(ori_name + "_Int8ConvReluConv2D")
                           .set_input_x(dataX)
                           .set_input_filter(dataW)
                           .set_input_bias(dataB)
                           .set_attr_strides(tbeAttr.strides)
                           .set_attr_pads(tbeAttr.pads)
                           .set_attr_dilations(tbeAttr.dilations)
                           .set_attr_groups(tbeAttr.groups)
                           .set_attr_data_format(tbeAttr.data_format);
                break;
            default:
                OP_LOGE("Int8ConvRelu", "the num of inputs is incorrect.");
                return FAILED;
        }
        if (SetInt8Format(conv, tbeAttr.dim_size, format_map[tbeAttr.data_format]) != SUCCESS) {
            OP_LOGE("Int8ConvRelu", "set format for input and output of conv failed.");
            return FAILED;
        }
    } else {
        OP_LOGE("Int8ConvRelu", "just support 4D input, transform failed.");
        return FAILED;
    }

    ge::Tensor scalar_const_scale = CreateScalar(tbeAttr.ascend_dequant_scale, ge::DT_FLOAT);
    auto const_op = op::Const(ori_name + "_scale").set_attr_value(scalar_const_scale);
    ge::Operator ascend_deq = op::AscendDequant("Int8ConvReluAscendDeq")
                                  .set_input_x(conv)
                                  .set_input_deq_scale(const_op)
                                  .set_attr_sqrt_mode(false)
                                  .set_attr_relu_flag(false)
                                  .set_attr_dtype(DT_FLOAT16);
    if (SetInt8Format(ascend_deq, tbeAttr.dim_size, format_map[tbeAttr.data_format]) != SUCCESS) {
        OP_LOGE("Int8ConvRelu", "set format for input and output of ascend dequant failed.");
        return FAILED;
    }
    ge::Operator relu = op::Relu(ori_name + "_Int8ConvReluRelu").set_input_x(ascend_deq);
    if (SetInt8Format(relu, tbeAttr.dim_size, format_map[tbeAttr.data_format]) != SUCCESS) {
        OP_LOGE("Int8ConvRelu", "set format for input and output of relu failed.");
        return FAILED;
    }
    ge::Operator ascend_quant = op::AscendQuant(ori_name + "_Int8ConvReluAscendQuant")
                                    .set_input_x(relu)
                                    .set_attr_scale(tbeAttr.ascend_quant_scale)
                                    .set_attr_offset(tbeAttr.ascend_quant_offset)
                                    .set_attr_sqrt_mode(false)
                                    .set_attr_round_mode("Round");
    if (SetInt8Format(ascend_quant, tbeAttr.dim_size, format_map[tbeAttr.data_format]) != SUCCESS) {
        OP_LOGE("Int8ConvRelu", "set format for input and output of ascend quant failed.");
        return FAILED;
    }
    outputs.emplace_back(ascend_quant, std::vector<std::size_t>{0});
    graph.SetInputs(inputs).SetOutputs(outputs);
    return SUCCESS;
}

REGISTER_CUSTOM_OP("PartitionedCall")
    .FrameworkType(ONNX)
    .OriginOpType({"ai.onnx::8::Int8ConvRelu", "ai.onnx::9::Int8ConvRelu", "ai.onnx::10::Int8ConvRelu",
                   "ai.onnx::11::Int8ConvRelu", "ai.onnx::12::Int8ConvRelu", "ai.onnx::13::Int8ConvRelu",
                   "ai.onnx::14::Int8ConvRelu", "ai.onnx::15::Int8ConvRelu", "ai.onnx::16::Int8ConvRelu"})
    .ParseParamsByOperatorFn(ParseParamsInt8ConvRelu)
    .ParseOpToGraphFn(ParseOpToGraphInt8ConvRelu)
    .ImplyType(ImplyType::TVM);
} // namespace domi
