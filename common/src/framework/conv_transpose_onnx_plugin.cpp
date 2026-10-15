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
// 仅提供拆图所需的 op::Conv2DTranspose / op::Conv3DTranspose（本仓无对应 *_proto.h），不涉及 protobuf
#include "op_nn_proto_extend.h"
#include "nn_onnx_plugin_util.h"

namespace domi {
using namespace ge;
static const int INPUT_4D = 4;
static const int INPUT_5D = 5;
static const int INPUT_NUM_2 = 2;
static const int INPUT_NUM_3 = 3;
static const int kIndex = 2;
static const int kLen2 = 2;
static const int kLen3 = 3;
static const int ONNX_1D_ATTR_PAD_LEN = 2;
// 对应迁移前 ge::onnx::AttributeProto 的 type 取值
static const int32_t ATTR_TYPE_INT = 2;
static const int32_t ATTR_TYPE_STRING = 3;
static const int32_t ATTR_TYPE_INTS = 7;
bool is_set_output_shape = false;
bool is_set_auto_pad = false;
struct ConvTransposeAttr {
    std::vector<int64_t> dilations = {1, 1, 1, 1};
    std::vector<int64_t> strides = {1, 1, 1, 1};
    std::vector<int64_t> pads = {0, 0, 0, 0};
    int64_t groups = 1;
    std::string data_format = "NCHW";
    std::vector<int64_t> input_size = {0, 0, 0, 0};
    std::string auto_pad = "NOTSET";
    std::vector<int64_t> output_padding = {0, 0, 0, 0};
    int dim_size = 4;
    int input_num = 2;
    bool trans_2d = false;
    std::vector<int64_t> output_shape = {0, 0, 0, 0};
    int64_t fixed_shift_value = 0;
};

using json = nlohmann::json;

// 解耦 protobuf 后内联原 onnx_common.h 中 Vec2Tensor 的实现（语义完全一致）
template <typename T>
inline ge::Tensor Vec2Tensor(std::vector<T>& vals, const std::vector<int64_t>& dims, ge::DataType dtype,
                             ge::Format format = ge::FORMAT_ND)
{
    ge::Shape shape(dims);
    ge::TensorDesc desc(shape, format, dtype);
    ge::Tensor tensor(desc, reinterpret_cast<uint8_t*>(vals.data()), vals.size() * sizeof(T));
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

static Status AttrUpdate(std::vector<int32_t>& dst, std::vector<int32_t>& src, int offset, int count,
                         const ge::AscendString& op_name)
{
    if ((int)src.size() < count) {
        OP_LOGE(op_name.GetString(), "attr size[%d] should >= [%d]", (int)src.size(), count);
        return FAILED;
    }
    for (int i = 0; i < count; ++i) {
        dst[offset + i] = src[i];
    }
    return SUCCESS;
}

static void GetIntsValue(const json& attr, std::vector<int32_t>& ints_value)
{
    // 迁移前的 attr.ints()：GE 序列化会省略空列表的 "ints" 字段，此时等价于空列表
    if (!attr.contains("ints") || !attr["ints"].is_array()) {
        return;
    }
    for (const json& value : attr["ints"]) {
        ints_value.push_back(static_cast<int32_t>(value.get<int64_t>()));
    }
}

static void SetIntListValue(const std::vector<int32_t>& ints_value, std::vector<int32_t>& int_list)
{
    for (auto value : ints_value) {
        int_list.push_back(value);
    }
}

static void GetPadList(const std::vector<int32_t>& ints_value, std::vector<int32_t>& pad_list)
{
    unsigned int len = static_cast<unsigned int>(ints_value.size());
    for (unsigned int i = 0; i < len / 2; i++) {
        pad_list.push_back(ints_value[i]);
        pad_list.push_back(ints_value[i + len / 2]);
    }
}

static void SetPadsAttr(std::vector<int32_t>& pad_list, int out_len, ge::Operator& op)
{
    if (!pad_list.empty()) {
        for (int i = static_cast<int>(pad_list.size()); i < kLen2 * out_len; ++i) {
            auto it = pad_list.begin();
            pad_list.insert(it, 0);
        }
    }
    op.SetAttr("pads", pad_list);
}

static void SetSingleValueAttr(const json& attr, const std::string& attr_name, const int32_t attr_type,
                               ge::Operator& op)
{
    if (attr_name == "group" && attr_type == ATTR_TYPE_INT) {
        // GE 序列化 int 属性时会省略值为 0 的 "i" 字段，此时取 0，不回落默认值
        op.SetAttr("groups", attr.contains("i") ? attr["i"].get<int64_t>() : 0);
    } else if (attr_name == "auto_pad" && attr_type == ATTR_TYPE_STRING) {
        op.SetAttr("auto_pad", attr.contains("s") ? attr["s"].get<std::string>() : std::string(""));
        is_set_auto_pad = true;
    } else if (attr_name == "fixed_shift_value" && attr_type == ATTR_TYPE_INT) {
        op.SetAttr("fixed_shift_value", attr.contains("i") ? attr["i"].get<int64_t>() : 0);
    }
}

static Status SetAttrToOpConvTranspose(const ge::Operator& op_src, ge::Operator& op)
{
    ge::AscendString op_name;
    if (op.GetName(op_name) != ge::GRAPH_SUCCESS) {
        OP_LOGE("", "failed to get op_name");
        return FAILED;
    }
    std::vector<int32_t> strides_list = {1, 1};
    std::vector<int32_t> dilations_list = {1, 1};
    std::vector<int32_t> pad_list;
    std::vector<int32_t> out_pads_list;
    std::vector<int32_t> out_shape_list;
    bool is_trans_2d = false;
    bool is_have_kenel_shape = false;
    int dim_size = 4;

    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                // 迁移前逐条扫描全部属性、命中后不 break：同名属性重复出现时后者生效
                for (json& attr : attrs["attribute"]) {
                    const std::string attr_name = attr.value("name", "");
                    // 迁移前的 attr.type() 校验：类型与声明不符时按缺失处理
                    const int32_t attr_type = attr.contains("type") ? attr["type"].get<int32_t>() : 0;
                    if (attr_type == ATTR_TYPE_INTS) {
                        std::vector<int32_t> ints_value;
                        GetIntsValue(attr, ints_value);
                        if (attr_name == "strides") {
                            SetIntListValue(ints_value, strides_list);
                            if (ints_value.size() == 1) {
                                strides_list.push_back(ints_value[0]);
                            }
                            op.SetAttr("strides", strides_list);
                        } else if (attr_name == "dilations") {
                            if (ints_value.size() == 1) {
                                dilations_list.push_back(1);
                            }
                            SetIntListValue(ints_value, dilations_list);
                            op.SetAttr("dilations", dilations_list);
                        } else if (attr_name == "pads") {
                            unsigned int len = static_cast<unsigned int>(ints_value.size());
                            if (len & 1) {
                                OP_LOGE(op_name.GetString(), "The length of pads is odd, failed to transform.");
                                return FAILED;
                            }
                            if (len == ONNX_1D_ATTR_PAD_LEN) {
                                pad_list.push_back(0);
                                pad_list.push_back(0);
                            }
                            GetPadList(ints_value, pad_list);
                        } else if (attr_name == "output_padding") {
                            if (ints_value.size() == 1) {
                                out_pads_list.push_back(0);
                            }
                            SetIntListValue(ints_value, out_pads_list);
                        } else if (attr_name == "output_shape") {
                            SetIntListValue(ints_value, out_shape_list);
                            is_set_output_shape = true;
                        } else if (attr_name == "kernel_shape") {
                            int len = static_cast<int>(ints_value.size());
                            is_have_kenel_shape = true;
                            is_trans_2d = len == 1;
                            dim_size = len >= kLen3 ? INPUT_5D : INPUT_4D;
                        }
                    } else {
                        SetSingleValueAttr(attr, attr_name, attr_type, op);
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

    if (!is_have_kenel_shape) {
        OP_LOGE(op_name.GetString(), "attr kernel_shape must have value");
        return FAILED;
    }

    int out_len = dim_size - kLen2;
    if (!out_pads_list.empty()) {
        std::vector<int32_t> out_pads_list_new(out_len + kLen2, 0);
        if (AttrUpdate(out_pads_list_new, out_pads_list, kIndex, out_len, op_name) != SUCCESS) {
            return FAILED;
        }
        op.SetAttr("output_padding", out_pads_list_new);
    }

    if (!out_shape_list.empty()) {
        if ((int)out_shape_list.size() < out_len) {
            OP_LOGE(op_name.GetString(), "attr output shape size[%d] should >= [%d]", (int)out_shape_list.size(),
                    out_len);
            return FAILED;
        }
        int offset = (int)out_shape_list.size() - out_len;
        std::vector<int32_t> out_shape_list_new(out_shape_list.begin() + offset, out_shape_list.end());
        op.SetAttr("output_shape", out_shape_list_new);
    }
    SetPadsAttr(pad_list, out_len, op);

    bool is_set_auto_pad_attr = is_set_output_shape && !is_set_auto_pad;
    if (is_set_auto_pad_attr) {
        op.SetAttr("auto_pad", "SAME_LOWER");
    }

    op.SetAttr("dim_size", dim_size);
    op.SetAttr("trans_2d", is_trans_2d);

    return SUCCESS;
}

static Status ParseParamsConvTranspose(const ge::Operator& op_src, ge::Operator& op_dest)
{
    // 迁移前取 node->input_size()，解耦后取 op_src 已挂载的输入个数
    int n = static_cast<int>(GetOnnxInputCount(op_src));
    op_dest.SetAttr("input_num", n);
    // 迁移前取 node->name()，解耦后取 op_src 的算子名
    op_dest.SetAttr("name", GetOpName(op_src));
    op_dest.DynamicInputRegister("args", n);
    op_dest.DynamicOutputRegister("output", 1);
    op_dest.SetAttr("original_type", "ai.onnx::11::ConvTranspose");

    if (SetAttrToOpConvTranspose(op_src, op_dest) != SUCCESS) {
        return FAILED;
    }
    return SUCCESS;
}

static Status SetFormatConvTranspose(ge::Operator& op, const int& dims)
{
    if (dims == INPUT_4D) {
        auto ret_x = ChangeFormatFromOnnx(op, 1, ge::FORMAT_NCHW, true);
        if (ret_x != ge::GRAPH_SUCCESS) {
            OP_LOGE("ConvTranspose", "failed to update fmap format.");
            return FAILED;
        }
        auto ret_w = ChangeFormatFromOnnx(op, kIndex, ge::FORMAT_NCHW, true);
        if (ret_w != ge::GRAPH_SUCCESS) {
            OP_LOGE("ConvTranspose", "failed to update filter format.");
            return FAILED;
        }
        auto ret_y = ChangeFormatFromOnnx(op, 0, ge::FORMAT_NCHW, false);
        if (ret_y != ge::GRAPH_SUCCESS) {
            OP_LOGE("ConvTranspose", "failed to update output format.");
            return FAILED;
        }
    } else if (dims == INPUT_5D) {
        auto ret_x = ChangeFormatFromOnnx(op, 1, ge::FORMAT_NCDHW, true);
        if (ret_x != ge::GRAPH_SUCCESS) {
            OP_LOGE("ConvTranspose", "failed to update fmap format.");
            return FAILED;
        }
        auto ret_w = ChangeFormatFromOnnx(op, kIndex, ge::FORMAT_NCDHW, true);
        if (ret_w != ge::GRAPH_SUCCESS) {
            OP_LOGE("ConvTranspose", "failed to update filter format.");
            return FAILED;
        }
        auto ret_y = ChangeFormatFromOnnx(op, 0, ge::FORMAT_NCDHW, false);
        if (ret_y != ge::GRAPH_SUCCESS) {
            OP_LOGE("ConvTranspose", "failed to update output format.");
            return FAILED;
        }
    } else {
        OP_LOGE("ConvTranspose", "The input tensor is not 4D/5D, failed to set format.");
        return FAILED;
    }
    return SUCCESS;
}

static Status GetConvTransposeAttr(const ge::Operator& op, ConvTransposeAttr& convTransposeAttr)
{
    op.GetAttr("strides", convTransposeAttr.strides);
    op.GetAttr("pads", convTransposeAttr.pads);
    op.GetAttr("dilations", convTransposeAttr.dilations);
    op.GetAttr("auto_pad", convTransposeAttr.auto_pad);
    std::string pad_mode = convTransposeAttr.auto_pad;
    op.GetAttr("output_shape", convTransposeAttr.output_shape);
    op.GetAttr("trans_2d", convTransposeAttr.trans_2d);
    auto ret_output_padding = op.GetAttr("output_padding", convTransposeAttr.output_padding);

    if (op.GetAttr("dim_size", convTransposeAttr.dim_size) != SUCCESS) {
        OP_LOGE("ConvTranspose", "failed to get dim size from op");
        return FAILED;
    }

    if (op.GetAttr("input_num", convTransposeAttr.input_num) != SUCCESS) {
        OP_LOGE("ConvTranspose", "failed to get number of input from op.");
        return FAILED;
    }
    if (op.GetAttr("groups", convTransposeAttr.groups) != SUCCESS)
        convTransposeAttr.groups = 1;

    if (op.GetAttr("fixed_shift_value", convTransposeAttr.fixed_shift_value) != SUCCESS) {
        convTransposeAttr.fixed_shift_value = 0;
    }

    if (op.GetAttr("data_format", convTransposeAttr.data_format) != SUCCESS) {
        std::string data_format = convTransposeAttr.dim_size == INPUT_5D ? "NCDHW" : "NCHW";
        convTransposeAttr.data_format = data_format;
    }
    if (ret_output_padding != SUCCESS) {
        if (convTransposeAttr.dim_size == INPUT_5D) {
            std::vector<int64_t> output_padding_list = {0, 0, 0, 0, 0};
            convTransposeAttr.output_padding = output_padding_list;
        } else {
            std::vector<int64_t> output_padding_list = {0, 0, 0, 0};
            convTransposeAttr.output_padding = output_padding_list;
        }
    }
    std::vector<int64_t> strides_list_default = {1, 1, 1, 1};
    std::vector<int64_t> dilations_list_default = {1, 1, 1, 1};
    std::vector<int64_t> pad_list_default = {0, 0, 0, 0};
    std::vector<int64_t> input_size = {0, 0, 0, 0};
    if (convTransposeAttr.dim_size == INPUT_5D) {
        strides_list_default.push_back(1);
        dilations_list_default.push_back(1);
        pad_list_default.push_back(0);
        pad_list_default.push_back(0);
        input_size.push_back(0);
    }
    convTransposeAttr.input_size = input_size;
    if ((int)convTransposeAttr.strides.size() != convTransposeAttr.dim_size)
        convTransposeAttr.strides = strides_list_default;
    if ((int)convTransposeAttr.dilations.size() != convTransposeAttr.dim_size)
        convTransposeAttr.dilations = dilations_list_default;
    if ((int)convTransposeAttr.pads.size() == 0)
        convTransposeAttr.pads = pad_list_default;
    return SUCCESS;
}

static Status ParseOpToGraphConvTranspose(const ge::Operator& op, Graph& graph)
{
    std::string ori_name;
    if (op.GetAttr("name", ori_name) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "failed to get name from op.");
        return FAILED;
    }

    ConvTransposeAttr tbeAttr;
    if (GetConvTransposeAttr(op, tbeAttr) != SUCCESS) {
        return FAILED;
    }

    ge::Operator dataX = op::Data(ori_name + "_dataX").set_attr_index(0);
    ge::Operator dataW = op::Data(ori_name + "_dataW").set_attr_index(1);
    std::vector<Operator> inputs{dataX, dataW};
    std::vector<std::pair<Operator, std::vector<size_t>>> outputs;
    ge::Operator convTranspose;
    ge::Operator dataB;

    std::vector<int64_t> dims = {(int)tbeAttr.input_size.size()};
    auto input_size_tensor = Vec2Tensor(tbeAttr.input_size, dims, ge::DT_INT64);
    auto const_input_size = op::Const(ori_name + "_Const").set_attr_value(input_size_tensor);

    if (tbeAttr.dim_size == INPUT_4D) {
        if (tbeAttr.trans_2d) {
            ge::Operator::OpListInt axes = {2};
            dataX = op::Unsqueeze(ori_name + "_UnsqueezeX").set_input_x(dataX).set_attr_axes(axes);
            dataW = op::Unsqueeze(ori_name + "_UnsqueezeW").set_input_x(dataW).set_attr_axes(axes);
        }
        switch (tbeAttr.input_num) {
            case INPUT_NUM_2:
                convTranspose = op::Conv2DTranspose(ori_name + "_Conv2DTranspose")
                                    .set_input_x(dataX)
                                    .set_input_filter(dataW)
                                    .set_input_input_size(const_input_size)
                                    .set_attr_strides(tbeAttr.strides)
                                    .set_attr_pads(tbeAttr.pads)
                                    .set_attr_dilations(tbeAttr.dilations)
                                    .set_attr_groups(tbeAttr.groups)
                                    .set_attr_output_padding(tbeAttr.output_padding)
                                    .set_attr_data_format(tbeAttr.data_format);
                break;
            case INPUT_NUM_3:
                dataB = op::Data(ori_name + "_dataB").set_attr_index(INPUT_NUM_3 - 1);
                inputs.push_back(dataB);
                convTranspose = op::Conv2DTranspose(ori_name + "_Conv2DTranspose")
                                    .set_input_x(dataX)
                                    .set_input_filter(dataW)
                                    .set_input_input_size(const_input_size)
                                    .set_input_bias(dataB)
                                    .set_attr_strides(tbeAttr.strides)
                                    .set_attr_pads(tbeAttr.pads)
                                    .set_attr_dilations(tbeAttr.dilations)
                                    .set_attr_groups(tbeAttr.groups)
                                    .set_attr_output_padding(tbeAttr.output_padding)
                                    .set_attr_data_format(tbeAttr.data_format);
                break;
            default:
                OP_LOGE("ConvTranspose", "the num of inputs is incorrect.");
                return FAILED;
        }
        if (SetFormatConvTranspose(convTranspose, tbeAttr.dim_size) != SUCCESS) {
            return FAILED;
        }
        if (tbeAttr.trans_2d) {
            ge::Operator::OpListInt axis = {2};
            convTranspose = op::Squeeze(ori_name + "_SqueezeY").set_input_x(convTranspose).set_attr_axis(axis);
        }
    } else if (tbeAttr.dim_size == INPUT_5D) {
        switch (tbeAttr.input_num) {
            case INPUT_NUM_2:
                convTranspose = op::Conv3DTranspose(ori_name + "_Conv3DTranspose")
                                    .set_input_x(dataX)
                                    .set_input_filter(dataW)
                                    .set_input_input_size(const_input_size)
                                    .set_attr_strides(tbeAttr.strides)
                                    .set_attr_pads(tbeAttr.pads)
                                    .set_attr_dilations(tbeAttr.dilations)
                                    .set_attr_groups(tbeAttr.groups)
                                    .set_attr_output_padding(tbeAttr.output_padding)
                                    .set_attr_data_format(tbeAttr.data_format);
                break;
            case INPUT_NUM_3:
                dataB = op::Data(ori_name + "_dataB").set_attr_index(INPUT_NUM_3 - 1);
                inputs.push_back(dataB);
                convTranspose = op::Conv3DTranspose(ori_name + "_Conv3DTranspose")
                                    .set_input_x(dataX)
                                    .set_input_filter(dataW)
                                    .set_input_bias(dataB)
                                    .set_input_input_size(const_input_size)
                                    .set_attr_strides(tbeAttr.strides)
                                    .set_attr_pads(tbeAttr.pads)
                                    .set_attr_dilations(tbeAttr.dilations)
                                    .set_attr_groups(tbeAttr.groups)
                                    .set_attr_output_padding(tbeAttr.output_padding)
                                    .set_attr_data_format(tbeAttr.data_format);
                break;
            default:
                OP_LOGE("ConvTranspose", "the num of inputs is incorrect.");
                return FAILED;
        }
        if (SetFormatConvTranspose(convTranspose, tbeAttr.dim_size) != SUCCESS) {
            return FAILED;
        }
    } else {
        OP_LOGE("ConvTranspose", "just support 4D or 5D input, failed to transform.");
        return FAILED;
    }

    convTranspose.SetAttr("auto_pad", tbeAttr.auto_pad);
    convTranspose.SetAttr("output_shape", tbeAttr.output_shape);
    convTranspose.SetAttr("fixed_shift_value", tbeAttr.fixed_shift_value);
    outputs.emplace_back(convTranspose, std::vector<std::size_t>{0});
    graph.SetInputs(inputs).SetOutputs(outputs);
    return SUCCESS;
}

REGISTER_CUSTOM_OP("PartitionedCall")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::ConvTranspose"), ge::AscendString("ai.onnx::9::ConvTranspose"),
                   ge::AscendString("ai.onnx::10::ConvTranspose"), ge::AscendString("ai.onnx::11::ConvTranspose"),
                   ge::AscendString("ai.onnx::12::ConvTranspose"), ge::AscendString("ai.onnx::13::ConvTranspose"),
                   ge::AscendString("ai.onnx::14::ConvTranspose"), ge::AscendString("ai.onnx::15::ConvTranspose"),
                   ge::AscendString("ai.onnx::16::ConvTranspose"), ge::AscendString("ai.onnx::17::ConvTranspose"),
                   ge::AscendString("ai.onnx::18::ConvTranspose")})
    .ParseParamsByOperatorFn(ParseParamsConvTranspose)
    .ParseOpToGraphFn(ParseOpToGraphConvTranspose)
    .ImplyType(ImplyType::TVM);
} // namespace domi
