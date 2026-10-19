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
#include "nlohmann/json.hpp"
#include "op_nn_proto_extend.h"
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
using OpDesc = std::shared_ptr<ge::OpDesc>;

static constexpr int ONNX_ATTR_FLOAT = 1;
static constexpr int ONNX_ATTR_INT = 2;
static constexpr int ONNX_ATTR_STRING = 3;
static constexpr int ONNX_ATTR_INTS = 7;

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

static Status ParseParamsInt8Conv(const ge::Operator& op_src, ge::Operator& op_dest)
{
    op_dest.DynamicInputRegister("x", 3);
    op_dest.DynamicOutputRegister("output", 1);
    op_dest.SetAttr("original_type", "ai.onnx::11::Int8Conv");

    OnnxInt8ConvInfo tbeAttr;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (json& attr : attrs["attribute"]) {
                    std::string attr_name = attr.value("name", "");
                    int64_t attr_type = attr.value("type", 0);
                    if (attr_name == "strides" && attr_type == ONNX_ATTR_INTS) {
                        if (attr.contains("ints") && attr["ints"].is_array()) {
                            for (const auto& v : attr["ints"]) {
                                tbeAttr.strides.push_back(static_cast<int>(v.get<int64_t>()));
                            }
                        }
                    } else if (attr_name == "pads" && attr_type == ONNX_ATTR_INTS) {
                        if (attr.contains("ints") && attr["ints"].is_array()) {
                            for (const auto& v : attr["ints"]) {
                                tbeAttr.pads.push_back(static_cast<int>(v.get<int64_t>()));
                            }
                        }
                    } else if (attr_name == "dilations" && attr_type == ONNX_ATTR_INTS) {
                        if (attr.contains("ints") && attr["ints"].is_array()) {
                            for (const auto& v : attr["ints"]) {
                                tbeAttr.dilations.push_back(static_cast<int>(v.get<int64_t>()));
                            }
                        }
                    } else if (attr_name == "groups" && attr_type == ONNX_ATTR_INT) {
                        tbeAttr.groups = static_cast<int>(attr.contains("i") ? attr["i"].get<int64_t>() : 0);
                    } else if (attr_name == "Y_scale" && attr_type == ONNX_ATTR_FLOAT) {
                        float val = 0.0f;
                        if (attr.contains("f")) {
                            std::string f_str = attr["f"];
                            if (!StrToFloat(f_str, val)) {
                                OP_LOGE("Int8Conv", "invalid Y_scale value: %s", f_str.c_str());
                                return FAILED;
                            }
                        }
                        tbeAttr.Y_scale = val;
                    } else if (attr_name == "Y_zero_point" && attr_type == ONNX_ATTR_INT) {
                        tbeAttr.Y_zero_point = attr.contains("i") ? attr["i"].get<int64_t>() : 0;
                    } else if (attr_name.find("scale") != std::string::npos) {
                        // 迁移前无 type 校验：attr.f() 对非 FLOAT 属性返回 0.0
                        float val = 0.0f;
                        if (attr.contains("f")) {
                            std::string f_str = attr["f"];
                            if (!StrToFloat(f_str, val)) {
                                OP_LOGE("Int8Conv", "invalid scale value: %s", f_str.c_str());
                                return FAILED;
                            }
                        }
                        tbeAttr.scale.push_back(val);
                    } else if (attr_name == "order" && attr_type == ONNX_ATTR_STRING) {
                        tbeAttr.order = attr.contains("s") ? attr["s"].get<std::string>() : "";
                    }
                }
            }
        } catch (const nlohmann::json::exception& e) {
            OP_LOGE("Int8Conv", "JSON parse error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE("Int8Conv", "get unknown exception, please check compile info json.");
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

    op_dest.SetAttr("name", GetOpName(op_src));
    op_dest.SetAttr("strides", tbeAttr.strides);
    op_dest.SetAttr("pads", tbeAttr.pads);
    op_dest.SetAttr("dilations", tbeAttr.dilations);
    op_dest.SetAttr("groups", tbeAttr.groups);
    op_dest.SetAttr("Y_scale", tbeAttr.Y_scale);
    op_dest.SetAttr("Y_zero_point", tbeAttr.Y_zero_point);
    op_dest.SetAttr("scale", tbeAttr.scale[SCALE_INDEX]);
    op_dest.SetAttr("order", tbeAttr.order);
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
