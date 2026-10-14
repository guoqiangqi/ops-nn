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

#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"
#include "stub_ops.h"
#include "op_nn_proto_extend.h"
#include "quant/ascend_dequant/op_graph/ascend_dequant_proto.h"
#include "quant/ascend_quant/op_graph/ascend_quant_proto.h"
#include "activation/relu/op_graph/relu_proto.h"
#include "conv/conv2d/op_graph/conv2d_proto.h"

namespace {
constexpr int X_INDEX = 0;
constexpr int FILTER_INDEX = 1;
constexpr int BIAS_INDEX = 2;
} // namespace

namespace domi {
using json = nlohmann::json;
const int kTypeFloat = 1;
const int kTypeInt = 2;
const int kTypeString = 3;
const int kTypeInts = 7;

using OpDesc = std::shared_ptr<ge::OpDesc>;
using namespace ge;
static const int INPUT_4D = 4;
static const int INPUT_NUM_2 = 2;
static const int INPUT_NUM_3 = 3;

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

static Status SetAttrToInt8Op(const json& attr_array, ge::Operator& op)
{
    std::vector<int32_t> strides_list;
    std::vector<int32_t> dilations_list;
    std::vector<int32_t> pad_list;
    std::vector<int32_t> kernel_list;
    std::map<string, float> scale_map;
    std::map<string, int> offset_map;

    for (const json& attr : attr_array) {
        const std::string attr_name = attr.value("name", "");
        const int64_t attr_type = attr.value("type", static_cast<int64_t>(0));
        if (attr_name == "strides" && attr_type == kTypeInts) {
            const std::vector<int64_t> ints = attr.value("ints", std::vector<int64_t>{});
            for (const int64_t v : ints) {
                strides_list.push_back(static_cast<int32_t>(v));
            }
            op.SetAttr("strides", strides_list);
        } else if (attr_name == "dilations" && attr_type == kTypeInts) {
            const std::vector<int64_t> ints = attr.value("ints", std::vector<int64_t>{});
            for (const int64_t v : ints) {
                dilations_list.push_back(static_cast<int32_t>(v));
            }
            op.SetAttr("dilations", dilations_list);
        } else if (attr_name == "pads" && attr_type == kTypeInts) {
            const std::vector<int64_t> ints = attr.value("ints", std::vector<int64_t>{});
            unsigned int len = static_cast<unsigned int>(ints.size());
            if (len & 1) {
                OP_LOGE("Int8ConvRelu", "The value lenth of pads is odd, transform failed.");
                return FAILED;
            }
            for (unsigned int i = 0; i < len / 2; i++) {
                pad_list.push_back(static_cast<int32_t>(ints[i]));
                pad_list.push_back(static_cast<int32_t>(ints[i + len / 2]));
            }
            op.SetAttr("pads", pad_list);
        } else if (attr_name == "group" && attr_type == kTypeInt) {
            op.SetAttr("groups", attr.value("i", static_cast<int64_t>(0)));
        } else if (attr_name == "kernels" && attr_type == kTypeInts) {
            const std::vector<int64_t> ints = attr.value("ints", std::vector<int64_t>{});
            for (const int64_t v : ints) {
                kernel_list.push_back(static_cast<int32_t>(v));
            }
            op.SetAttr("kernels", kernel_list);
        } else if (attr_name == "order" && attr_type == kTypeString) {
            op.SetAttr("data_format", attr.value("s", ""));
        } else if (attr_name.find("scale") != std::string::npos && attr_type == kTypeFloat) {
            // 原实现按 attr.f() 入 map；f 键缺省（proto3 省略 0 值）按 0.0 处理
            float scale_value = 0.0f;
            if (attr.contains("f")) {
                // float type in json has accuracy loss, so we use string type to store it
                std::string scale_str = attr["f"];
                if (!StrToFloat(scale_str, scale_value)) {
                    OP_LOGE("Int8ConvRelu", "invalid scale value: %s", scale_str.c_str());
                    return FAILED;
                }
            }
            scale_map[attr_name] = scale_value;
        } else if (attr_name.find("zero_point") != std::string::npos && attr_type == kTypeInt) {
            offset_map[attr_name] = attr.value("i", static_cast<int64_t>(0));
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
        ge::TensorDesc org_tensor = op.GetInputDesc(idx);
        org_tensor.SetOriginFormat(format);
        org_tensor.SetFormat(format);
        auto ret = op.UpdateInputDesc(idx, org_tensor);
        if (ret != ge::GRAPH_SUCCESS) {
            OP_LOGE("Int8ConvRelu", "change input of idx %zu format failed.", idx);
            return FAILED;
        }
    } else {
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
    op.SetAttr("name", GetOpName(op_src));
    int n = GetOnnxNodeInputSize(op_src);
    if (n == 0) {
        // "input" 属性列表缺失时（如 UT 直接构造的 op_src），回退读取已注册输入个数，
        // 与迁移前 NodeProto::input_size() 语义一致（实机解析链路上 GE 会挂 "input" 属性列表）
        n = static_cast<int>(op_src.GetInputsSize());
    }
    op.SetAttr("input_num", n);
    op.DynamicInputRegister("args", n);
    op.DynamicOutputRegister("output", 1);
    op.SetAttr("original_type", "ai.onnx::11::Int8ConvRelu");

    try {
        json attr_array = json::array();
        ge::AscendString attrs_string;
        if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                attr_array = attrs["attribute"];
            }
        }
        if (SetAttrToInt8Op(attr_array, op) != SUCCESS) {
            OP_LOGE("Int8ConvRelu", "set attr to operator failed");
            return FAILED;
        }
    } catch (const nlohmann::json::exception& e) {
        OP_LOGE("Int8ConvRelu", "JSON parse error: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE("Int8ConvRelu", "get unknown exception, please check compile info json.");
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
    std::map<string, ge::Format> format_map = {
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
