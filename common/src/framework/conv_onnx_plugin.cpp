/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "graph/graph.h"
#include "stub_ops.h"
#include "nlohmann/json.hpp"
#include "conv/conv3d/op_graph/conv3d_proto.h"
#include "conv/conv2d/op_graph/conv2d_proto.h"
#include "nn_onnx_plugin_util.h"

namespace domi {

using namespace ge;
using json = nlohmann::json;

static const int INPUT_4D = 4;
static const int INPUT_5D = 5;
static const int INPUT_NUM_2 = 2;
static const int INPUT_NUM_3 = 3;
static const int ONNX_1D_ATTR_LEN = 1;
static const int ONNX_1D_ATTR_PAD_LEN = 2;
static const int FIXED_SHIFT_VALUE_DEFAULT = 0;
// 对应迁移前 ge::onnx::AttributeProto 的 type 取值
static const int32_t ATTR_TYPE_INT = 2;
static const int32_t ATTR_TYPE_STRING = 3;
static const int32_t ATTR_TYPE_INTS = 7;

struct ConvAttr {
    std::vector<int64_t> dilations = {1, 1};
    std::vector<int64_t> strides = {1, 1};
    std::vector<int64_t> pads;
    int64_t groups;
    std::string data_format;
    int dim_size;
    int input_num;
    bool trans_2d = false;
    std::string auto_pad = "NOTSET";
    int64_t fixed_shift_value = FIXED_SHIFT_VALUE_DEFAULT;
};

// 解耦 protobuf 后内联原 onnx_common.h 中 ChangeFormatFromOnnx 的逻辑
static Status ChangeFormatFromOnnx(ge::Operator& op, const int idx, ge::Format format, bool is_input)
{
    if (is_input) {
        // op_dest 未挂接该位置的输入描述时（如 UT 中的裸 Operator）无可改写的描述，跳过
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
        // op_dest 未挂接该位置的输出描述时（如 UT 中的裸 Operator）无可改写的描述，跳过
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

static Status SetAttrToOp(const ge::Operator& op_src, ge::Operator& op)
{
    std::vector<int32_t> strides_list = {1, 1};
    std::vector<int32_t> dilations_list = {1, 1};
    std::vector<int32_t> pad_list;
    bool is_trans_2d = false;
    bool is_have_kernel_shape = false;
    int dim_size = INPUT_4D;

    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                // 迁移前为逐条扫描的顺序 if/else 链、无 break：同名属性重复出现时后者生效
                for (json& attr : attrs["attribute"]) {
                    const std::string attr_name = attr.value("name", "");
                    // 迁移前的 attr.type() 校验，类型与声明不符时按缺失处理
                    const int32_t attr_type = attr.contains("type") ? attr["type"].get<int32_t>() : 0;
                    if (attr_name == "strides" && attr_type == ATTR_TYPE_INTS) {
                        const std::vector<int64_t> attr_ints = GetIntsFromAttr(attr);
                        if (attr_ints.size() == static_cast<size_t>(ONNX_1D_ATTR_LEN)) {
                            strides_list.push_back(1);
                            is_trans_2d = true;
                        }
                        for (const int64_t value : attr_ints) {
                            strides_list.push_back(static_cast<int32_t>(value));
                        }
                        op.SetAttr("strides", strides_list);
                    } else if (attr_name == "dilations" && attr_type == ATTR_TYPE_INTS) {
                        const std::vector<int64_t> attr_ints = GetIntsFromAttr(attr);
                        if (attr_ints.size() == static_cast<size_t>(ONNX_1D_ATTR_LEN)) {
                            dilations_list.push_back(1);
                            is_trans_2d = true;
                        }
                        for (const int64_t value : attr_ints) {
                            dilations_list.push_back(static_cast<int32_t>(value));
                        }
                        op.SetAttr("dilations", dilations_list);
                    } else if (attr_name == "pads" && attr_type == ATTR_TYPE_INTS) {
                        const std::vector<int64_t> attr_ints = GetIntsFromAttr(attr);
                        const unsigned int len = static_cast<unsigned int>(attr_ints.size());
                        if (len & 1) {
                            OP_LOGE("Conv", "The value lenth of pads is odd, transform failed.");
                            return FAILED;
                        }
                        if (attr_ints.size() == static_cast<size_t>(ONNX_1D_ATTR_PAD_LEN)) {
                            pad_list.push_back(0);
                            pad_list.push_back(0);
                            is_trans_2d = true;
                        }
                        for (unsigned int i = 0; i < len / 2; i++) {
                            pad_list.push_back(static_cast<int32_t>(attr_ints[i]));
                            pad_list.push_back(static_cast<int32_t>(attr_ints[i + len / 2]));
                        }
                        op.SetAttr("pads", pad_list);
                    } else if (attr_name == "group" && attr_type == ATTR_TYPE_INT) {
                        // proto3 序列化会省略值为 0 的 "i" 字段，此时属性实际值为 0，不回落默认值
                        op.SetAttr("groups", attr.contains("i") ? attr["i"].get<int64_t>() : 0);
                    } else if (attr_name == "auto_pad" && attr_type == ATTR_TYPE_STRING) {
                        // GE 序列化会省略值为空的 "s" 字段，此时属性实际值为空字符串
                        op.SetAttr("auto_pad", attr.contains("s") ? attr["s"].get<std::string>() : std::string(""));
                    } else if (attr_name == "kernel_shape" && attr_type == ATTR_TYPE_INTS) {
                        const std::vector<int64_t> attr_ints = GetIntsFromAttr(attr);
                        is_have_kernel_shape = true;
                        is_trans_2d = attr_ints.size() >= 2 ? false : true;
                        dim_size = attr_ints.size() > 2 ? INPUT_5D : INPUT_4D;
                    } else if (attr_name == "fixed_shift_value" && attr_type == ATTR_TYPE_INT) {
                        op.SetAttr("fixed_shift_value", attr.contains("i") ? attr["i"].get<int64_t>() : 0);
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

    if (!is_have_kernel_shape) {
        if (strides_list.size() == 2 && dilations_list.size() == 2 && pad_list.empty()) {
            OP_LOGE(GetOpName(op).c_str(), "node must have attr (kernel_shape,pads,strides,dilations) at least one");
            return FAILED;
        }
        dim_size = (strides_list.size() == 5 || pad_list.size() == 6 || dilations_list.size() == 5) ? 5 : 4;
    }

    op.SetAttr("dim_size", dim_size);
    op.SetAttr("trans_2d", is_trans_2d);

    return SUCCESS;
}

static Status ParseParamsConv(const ge::Operator& op_src, ge::Operator& op)
{
    // 迁移前取 node->input_size()，解耦后优先读 ONNX 声明的输入个数（input 属性列表），取不到时回退描述符计数
    const int n = static_cast<int>(GetOnnxInputCount(op_src));
    op.SetAttr("input_num", n);
    // 迁移前取 node->name()，解耦后取 op_src 的算子名
    op.SetAttr("name", GetOpName(op_src));
    op.DynamicInputRegister("args", n);
    op.DynamicOutputRegister("output", 1);
    op.SetAttr("original_type", "ai.onnx::11::Conv");

    if (SetAttrToOp(op_src, op) != SUCCESS) {
        OP_LOGE("Conv", "set attr to operator failed");
        return FAILED;
    }

    return SUCCESS;
}

static Status SetFormat(ge::Operator& op, const int& dims)
{
    if (dims == INPUT_4D) {
        auto ret_x = ChangeFormatFromOnnx(op, 0, ge::FORMAT_NCHW, true);
        if (ret_x != ge::GRAPH_SUCCESS) {
            OP_LOGE("Conv", "update fmap format failed.");
            return FAILED;
        }
        auto ret_w = ChangeFormatFromOnnx(op, 1, ge::FORMAT_NCHW, true);
        if (ret_w != ge::GRAPH_SUCCESS) {
            OP_LOGE("Conv", "update filter format failed.");
            return FAILED;
        }
        auto ret_y = ChangeFormatFromOnnx(op, 0, ge::FORMAT_NCHW, false);
        if (ret_y != ge::GRAPH_SUCCESS) {
            OP_LOGE("Conv", "update output format failed.");
            return FAILED;
        }
    } else if (dims == INPUT_5D) {
        auto ret_x = ChangeFormatFromOnnx(op, 0, ge::FORMAT_NCDHW, true);
        if (ret_x != ge::GRAPH_SUCCESS) {
            OP_LOGE("Conv", "update fmap format failed.");
            return FAILED;
        }
        auto ret_w = ChangeFormatFromOnnx(op, 1, ge::FORMAT_NCDHW, true);
        if (ret_w != ge::GRAPH_SUCCESS) {
            OP_LOGE("Conv", "update filter format failed.");
            return FAILED;
        }
        auto ret_y = ChangeFormatFromOnnx(op, 0, ge::FORMAT_NCDHW, false);
        if (ret_y != ge::GRAPH_SUCCESS) {
            OP_LOGE("Conv", "update output format failed.");
            return FAILED;
        }
    } else {
        OP_LOGE("Conv", "The input tensor is not 4D/5D, set format failed.");
        return FAILED;
    }
    return SUCCESS;
}

static Status GetConvAttr(const ge::Operator& op, ConvAttr& convAttr)
{
    auto ret_strides = op.GetAttr("strides", convAttr.strides);
    auto ret_pads = op.GetAttr("pads", convAttr.pads);
    auto ret_dilations = op.GetAttr("dilations", convAttr.dilations);
    op.GetAttr("auto_pad", convAttr.auto_pad);
    std::string pad_mode = convAttr.auto_pad;

    if (ret_strides != SUCCESS && ret_pads != SUCCESS && ret_dilations != SUCCESS) {
        OP_LOGW("Conv",
                "get attr of strides or pads or dilations from op failed, can not distinguish 2D/3D, use default 2D,"
                " please set one of them obviously.");
    }
    if (op.GetAttr("dim_size", convAttr.dim_size) != SUCCESS) {
        OP_LOGE("Conv", "get dim size from op failed");
        return FAILED;
    }
    if (pad_mode != "NOTSET" && pad_mode != "VALID" && convAttr.dim_size == INPUT_5D) {
        OP_LOGE("Conv",
                "The attr of auto_pad is not NOTSET/VALID for 5D, unsupported other value for now, transform failed,"
                "may cause precision error.");
        return FAILED;
    }
    if (op.GetAttr("input_num", convAttr.input_num) != SUCCESS) {
        OP_LOGE("Conv", "get number of input from op failed");
        return FAILED;
    }
    if (op.GetAttr("groups", convAttr.groups) != SUCCESS)
        convAttr.groups = 1;

    if (op.GetAttr("data_format", convAttr.data_format) != SUCCESS) {
        std::string data_format = (convAttr.strides.size() == 5 || convAttr.pads.size() == 6 ||
                                   convAttr.dilations.size() == 5) ?
                                      "NCDHW" :
                                      "NCHW";
        convAttr.data_format = data_format;
    }

    if (op.GetAttr("trans_2d", convAttr.trans_2d) != SUCCESS) {
        OP_LOGW("Conv", "get the flag of convert 1d to 2d failed, use default.");
    }

    if (op.GetAttr("fixed_shift_value", convAttr.fixed_shift_value) != SUCCESS) {
        convAttr.fixed_shift_value = FIXED_SHIFT_VALUE_DEFAULT;
    }

    std::vector<int64_t> strides_list_default = {1, 1, 1, 1};
    std::vector<int64_t> dilations_list_default = {1, 1, 1, 1};
    std::vector<int64_t> pad_list_default = {0, 0, 0, 0};
    if (convAttr.dim_size == INPUT_5D) {
        strides_list_default.push_back(1);
        dilations_list_default.push_back(1);
        pad_list_default.push_back(0);
        pad_list_default.push_back(0);
    }

    if (convAttr.strides.size() == 2) {
        convAttr.strides = strides_list_default;
    }
    if (convAttr.dilations.size() == 2) {
        convAttr.dilations = dilations_list_default;
    }
    if (convAttr.pads.size() == 0) {
        convAttr.pads = pad_list_default;
    }
    return SUCCESS;
}

static Status ParseOpToGraphConv(const ge::Operator& op, Graph& graph)
{
    std::string ori_name;
    if (op.GetAttr("name", ori_name) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get name from op failed.");
        return FAILED;
    }

    ConvAttr tbeAttr;
    if (GetConvAttr(op, tbeAttr) != SUCCESS) {
        OP_LOGE("Conv", "get attr value failed.");
        return FAILED;
    }

    ge::Operator dataX = op::Data(ori_name + "_dataX").set_attr_index(0);
    ge::Operator dataW = op::Data(ori_name + "_dataW").set_attr_index(1);
    std::vector<Operator> inputs{dataX, dataW};
    std::vector<std::pair<Operator, std::vector<size_t>>> outputs;
    ge::Operator conv;
    ge::Operator dataB;
    ge::Operator squeeze;
    if (tbeAttr.dim_size == INPUT_4D) {
        if (tbeAttr.trans_2d) {
            ge::Operator::OpListInt axes = {2};
            dataX = op::Unsqueeze(ori_name + "_UnsqueezeX").set_input_x(dataX).set_attr_axes(axes);
            dataW = op::Unsqueeze(ori_name + "_UnsqueezeW").set_input_x(dataW).set_attr_axes(axes);
        }
        switch (tbeAttr.input_num) {
            case INPUT_NUM_2:
                conv = op::Conv2D(ori_name + "_Conv2D")
                           .set_input_x(dataX)
                           .set_input_filter(dataW)
                           .set_attr_strides(tbeAttr.strides)
                           .set_attr_pads(tbeAttr.pads)
                           .set_attr_dilations(tbeAttr.dilations)
                           .set_attr_groups(tbeAttr.groups)
                           .set_attr_data_format(tbeAttr.data_format);
                break;
            case INPUT_NUM_3:
                dataB = op::Data(ori_name + "_dataB").set_attr_index(INPUT_NUM_3 - 1);
                inputs.push_back(dataB);
                conv = op::Conv2D(ori_name + "_Conv2D")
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
                OP_LOGE("Conv", "the num of inputs is incorrect.");
                return FAILED;
        }
        if (SetFormat(conv, tbeAttr.dim_size) != SUCCESS) {
            OP_LOGE("Conv", "set format for input and output failed.");
            return FAILED;
        }
        if (tbeAttr.trans_2d) {
            ge::Operator::OpListInt axis = {2};
            squeeze = op::Squeeze(ori_name + "_SqueezeY").set_input_x(conv).set_attr_axis(axis);
        }
    } else if (tbeAttr.dim_size == INPUT_5D) {
        switch (tbeAttr.input_num) {
            case INPUT_NUM_2:
                conv = op::Conv3D(ori_name + "_Conv3D")
                           .set_input_x(dataX)
                           .set_input_filter(dataW)
                           .set_attr_strides(tbeAttr.strides)
                           .set_attr_pads(tbeAttr.pads)
                           .set_attr_dilations(tbeAttr.dilations)
                           .set_attr_groups(tbeAttr.groups)
                           .set_attr_data_format(tbeAttr.data_format);
                break;
            case INPUT_NUM_3:
                dataB = op::Data(ori_name + "_dataB").set_attr_index(INPUT_NUM_3 - 1);
                inputs.push_back(dataB);
                conv = op::Conv3D(ori_name + "_Conv3D")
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
                OP_LOGE("Conv", "the num of inputs is incorrect.");
                return FAILED;
        }
        if (SetFormat(conv, tbeAttr.dim_size) != SUCCESS) {
            OP_LOGE("Conv", "set format for input and output failed.");
            return FAILED;
        }
    } else {
        OP_LOGE("Conv", "just support 4D or 5D input, transform failed.");
        return FAILED;
    }

    conv.SetAttr("auto_pad", tbeAttr.auto_pad);
    conv.SetAttr("fixed_shift_value", tbeAttr.fixed_shift_value);

    auto outputOp = tbeAttr.trans_2d ? squeeze : conv;
    outputs.emplace_back(outputOp, std::vector<std::size_t>{0});
    graph.SetInputs(inputs).SetOutputs(outputs);
    return SUCCESS;
}

REGISTER_CUSTOM_OP("PartitionedCall")
    .FrameworkType(ONNX)
    .OriginOpType({"ai.onnx::8::Conv", "ai.onnx::9::Conv", "ai.onnx::10::Conv", "ai.onnx::11::Conv",
                   "ai.onnx::12::Conv", "ai.onnx::13::Conv", "ai.onnx::14::Conv", "ai.onnx::15::Conv",
                   "ai.onnx::16::Conv", "ai.onnx::17::Conv", "ai.onnx::18::Conv"})
    .ParseParamsByOperatorFn(ParseParamsConv)
    .ParseOpToGraphFn(ParseOpToGraphConv)
    .ImplyType(ImplyType::TVM);
} // namespace domi
