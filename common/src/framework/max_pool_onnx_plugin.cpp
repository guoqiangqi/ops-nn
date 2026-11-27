/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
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
#include "pooling/max_pool3_d/op_graph/max_pool3_d_proto.h"
#include "pooling/max_pool_v3/op_graph/max_pool_proto.h"
#include "pooling/max_pool_v3/op_graph/max_pool_v3_proto.h"
#include "nn_onnx_plugin_util.h"

extern "C" {
typedef int32_t rtError_t;
static const int32_t RT_ERROR_NONE = 0;
rtError_t rtGetSocVersion(char* version, const uint32_t maxLen);
}

using namespace std;
using namespace ge;

namespace domi {
using json = nlohmann::json;

static const int OUTPUT_SIZE = 1;
static const int LEN_ATTR_1D = 1;
// 对应 ONNX AttributeProto 的 type 枚举值
static constexpr int32_t ATTR_TYPE_INT = 2;
static constexpr int32_t ATTR_TYPE_STRING = 3;
static constexpr int32_t ATTR_TYPE_INTS = 7;

struct TbeAttr {
    bool trans_2d = false;
    std::vector<int64_t> ksize;
    std::vector<int64_t> strides;
    std::string padding_mode;
    std::vector<int64_t> pads;
    int64_t ceil_mode;
    std::vector<int64_t> dilation;
};

struct OnnxAttr {
    bool trans_2d = false;
    std::string auto_pad = "NOTSET";
    int64_t ceil_mode = 0;
    std::vector<int64_t> dilations;
    std::vector<int64_t> kernel_shape;
    std::vector<int64_t> pads;
    std::vector<int64_t> strides;
};

// 解耦 protobuf：属性改由 op_src 的 "attribute" JSON 字符串解析
static Status UpdateOnnxAttrFromOnnx(const ge::Operator& op_src, OnnxAttr& onnx_attr)
{
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            const char* attrs_cstr = attrs_string.GetString();
            if (attrs_cstr == nullptr) {
                return FAILED;
            }
            json attrs = json::parse(attrs_cstr);
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                // 逐条扫描属性、无 break：列表类属性重复出现时追加，标量类属性后出现者生效
                for (json& attr : attrs["attribute"]) {
                    if (!attr.is_object()) {
                        continue;
                    }
                    const std::string attr_name = attr.value("name", "");
                    // 属性 type 校验：type 与声明不符时按缺失处理
                    const int32_t attr_type = attr.contains("type") ? attr["type"].get<int32_t>() : 0;
                    if (attr_name == "kernel_shape" && attr_type == ATTR_TYPE_INTS) {
                        // GE 序列化 ints 属性时会省略空列表的 "ints" 字段，此时等价于空列表
                        std::vector<int64_t> attr_ints = {};
                        if (attr.contains("ints") && attr["ints"].is_array()) {
                            for (const json& value : attr["ints"]) {
                                attr_ints.push_back(value.get<int64_t>());
                            }
                        }
                        for (const int64_t value : attr_ints) {
                            onnx_attr.kernel_shape.push_back(value);
                        }
                        if (attr_ints.size() == static_cast<size_t>(LEN_ATTR_1D)) {
                            onnx_attr.kernel_shape.push_back(1);
                            onnx_attr.trans_2d = true;
                        }
                    } else if (attr_name == "strides" && attr_type == ATTR_TYPE_INTS) {
                        std::vector<int64_t> attr_ints = {};
                        if (attr.contains("ints") && attr["ints"].is_array()) {
                            for (const json& value : attr["ints"]) {
                                attr_ints.push_back(value.get<int64_t>());
                            }
                        }
                        for (const int64_t value : attr_ints) {
                            onnx_attr.strides.push_back(value);
                        }
                        if (attr_ints.size() == static_cast<size_t>(LEN_ATTR_1D)) {
                            onnx_attr.strides.push_back(1);
                        }
                    } else if (attr_name == "auto_pad" && attr_type == ATTR_TYPE_STRING) {
                        // GE 序列化会省略值为空的 "s" 字段，此时属性实际值为空串
                        onnx_attr.auto_pad = attr.contains("s") ? attr["s"].get<std::string>() : "";
                    } else if (attr_name == "pads" && attr_type == ATTR_TYPE_INTS) {
                        std::vector<int64_t> attr_ints = {};
                        if (attr.contains("ints") && attr["ints"].is_array()) {
                            for (const json& value : attr["ints"]) {
                                attr_ints.push_back(value.get<int64_t>());
                            }
                        }
                        const size_t len = attr_ints.size();
                        if (len & 1U) {
                            OP_LOGE(
                                "MaxPool",
                                "the length of pads must be even, such as [x1_begin, x2_begin...x1_end, x2_end,...]");
                            return FAILED;
                        }
                        for (size_t i = 0; i < len / 2U; i++) {
                            onnx_attr.pads.push_back(attr_ints[i]);
                            onnx_attr.pads.push_back(attr_ints[i + len / 2U]);
                        }
                        if (len / 2U == static_cast<size_t>(LEN_ATTR_1D)) {
                            onnx_attr.pads.push_back(0);
                            onnx_attr.pads.push_back(0);
                        }
                    } else if (attr_name == "ceil_mode" && attr_type == ATTR_TYPE_INT) {
                        // GE 序列化会省略值为 0 的 "i" 字段，此时属性取 0，不回落默认值
                        onnx_attr.ceil_mode = attr.contains("i") ? attr["i"].get<int64_t>() : 0;
                    } else if (attr_name == "dilations" && attr_type == ATTR_TYPE_INTS) {
                        std::vector<int64_t> attr_ints = {};
                        if (attr.contains("ints") && attr["ints"].is_array()) {
                            for (const json& value : attr["ints"]) {
                                attr_ints.push_back(value.get<int64_t>());
                            }
                        }
                        for (const int64_t value : attr_ints) {
                            onnx_attr.dilations.push_back(value);
                        }
                        if (attr_ints.size() == static_cast<size_t>(LEN_ATTR_1D)) {
                            // 一元时补的是首元素本身，不是常量 1
                            onnx_attr.dilations.push_back(attr_ints[0]);
                            onnx_attr.trans_2d = true;
                        }
                    } else if (attr_name == "storage_order" && attr_type == ATTR_TYPE_INT) {
                        // GE 序列化会省略值为 0 的 "i" 字段，此时等价 storage_order=0
                        const int64_t storage_order = attr.contains("i") ? attr["i"].get<int64_t>() : 0;
                        if (storage_order == 1) {
                            OP_LOGE("MaxPool", "only support storage_order=0, but 1 is obtained now.");
                            return FAILED;
                        }
                    }
                }
            }
        } catch (const nlohmann::json::exception& e) {
            OP_LOGE("MaxPool", "JSON parse error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE("MaxPool", "get unknown exception, please check compile info json.");
            return FAILED;
        }
    }
    if (onnx_attr.kernel_shape.size() == 0) {
        OP_LOGE("MaxPool", "kernel_shape is required attribute, but NONE is obtained now.");
        return FAILED;
    }
    return SUCCESS;
}

static void MaybeChangeAttr(std::vector<int64_t>& value, int64_t length, int64_t num)
{
    if (value.empty()) {
        value = std::vector<int64_t>(length, num);
    } else if (length == 4 && num != 0) {
        value.resize(length);
        value[3] = value[1];
        value[2] = value[0];
        value[1] = 1;
        value[0] = 1;
    }
}

static Status ParseParamsMaxPool(const ge::Operator& op_src, ge::Operator& op_dest)
{
    // 输出个数从 op_src 读 ONNX 声明个数（"output" 属性列表，
    // 取不到时回退描述符计数）。声明了 Indices 输出（个数 != 1）时不支持转换。
    if (GetOnnxOutputCount(op_src) != OUTPUT_SIZE) {
        OP_LOGE("MaxPool", "The output of Indices is not support, transforming failed.");
        return FAILED;
    }

    op_dest.DynamicInputRegister("x", 1);
    op_dest.DynamicOutputRegister("y", 1);
    op_dest.SetAttr("original_type", "ai.onnx::11::MaxPool");
    OnnxAttr node_attr;
    if (UpdateOnnxAttrFromOnnx(op_src, node_attr) != SUCCESS) {
        return FAILED;
    }

    int64_t dims = static_cast<int64_t>(node_attr.kernel_shape.size());
    if (dims != 2 && dims != 3) {
        OP_LOGE("MaxPool", "Only support 2D/3D, but the length of kernel_shape is %ld", dims);
        return FAILED;
    }
    if (!node_attr.pads.empty() && node_attr.pads.size() != static_cast<size_t>(dims) * 2) {
        OP_LOGE(GetOpName(op_dest).c_str(),
                "the size of pads must be 2 * kernel_shape dims(%ld), but %zu is obtained now.", dims,
                node_attr.pads.size());
        return FAILED;
    }
    if (!node_attr.strides.empty() && node_attr.strides.size() != static_cast<size_t>(dims)) {
        OP_LOGE(GetOpName(op_dest).c_str(),
                "the size of strides must be equal to kernel_shape dims(%ld), but %zu is obtained now.", dims,
                node_attr.strides.size());
        return FAILED;
    }
    if (!node_attr.dilations.empty() && node_attr.dilations.size() != static_cast<size_t>(dims)) {
        OP_LOGE(GetOpName(op_dest).c_str(),
                "the size of dilations must be equal to kernel_shape dims(%ld), but %zu is obtained now.", dims,
                node_attr.dilations.size());
        return FAILED;
    }

    // 节点名取 op_src 的算子名
    std::string onnx_op_name;
    if (GetOpNameChecked(op_src, onnx_op_name) != SUCCESS) {
        return FAILED;
    }
    op_dest.SetAttr("name", onnx_op_name);
    op_dest.SetAttr("dims", dims);
    op_dest.SetAttr("ceil_mode", node_attr.ceil_mode);
    op_dest.SetAttr("trans_2d", node_attr.trans_2d);
    std::map<string, string> padding_mode = {
        {"NOTSET", "CALCULATED"}, {"SAME_UPPER", "SAME"}, {"SAME_LOWER", "SAME"}, {"VALID", "VALID"}};
    op_dest.SetAttr("padding_mode", padding_mode[node_attr.auto_pad]);

    MaybeChangeAttr(node_attr.kernel_shape, dims == 2 ? dims + 2 : dims, 1);
    op_dest.SetAttr("ksize", node_attr.kernel_shape);

    MaybeChangeAttr(node_attr.strides, dims == 2 ? dims + 2 : dims, 1);
    op_dest.SetAttr("strides", node_attr.strides);

    MaybeChangeAttr(node_attr.pads, dims * 2, 0);
    op_dest.SetAttr("pads", node_attr.pads);

    if (dims == 3) {
        MaybeChangeAttr(node_attr.dilations, dims + 2, 1);
    } else {
        MaybeChangeAttr(node_attr.dilations, dims * 2, 1);
    }
    op_dest.SetAttr("dilation", node_attr.dilations);

    return SUCCESS;
}

static bool IsRegBasePlatform()
{
    char socVersion[256] = {0};
    if (rtGetSocVersion(socVersion, sizeof(socVersion)) != RT_ERROR_NONE) {
        OP_LOGE("MaxPool", "Get soc version failed, fallback to aicpu path.");
        return false;
    }
    std::string socStr(socVersion);
    bool isRegbase = (socStr.find("Ascend950") != std::string::npos || socStr.find("MC62") != std::string::npos);
    OP_LOGD("MaxPool", "IsRegBasePlatform check: soc_version=%s, is_regbase=%d.", socStr.c_str(), isRegbase);
    return isRegbase;
}

static Status UpdateTbeAttrFromOp(const Operator& op, TbeAttr& tbe_attr, int dims)
{
    if (op.GetAttr("ceil_mode", tbe_attr.ceil_mode) != SUCCESS) {
        OP_LOGE("MaxPool", "get ceil_mode from op failed");
        return FAILED;
    };
    if (op.GetAttr("padding_mode", tbe_attr.padding_mode) != SUCCESS) {
        OP_LOGE("MaxPool", "get padding_mode from op failed");
        return FAILED;
    };
    if (op.GetAttr("ksize", tbe_attr.ksize) != SUCCESS) {
        OP_LOGE("MaxPool", "get ksize from op failed");
        return FAILED;
    };
    if (op.GetAttr("strides", tbe_attr.strides) != SUCCESS) {
        OP_LOGE("MaxPool", "get strides from op failed");
        return FAILED;
    };
    if (op.GetAttr("pads", tbe_attr.pads) != SUCCESS) {
        OP_LOGE("MaxPool", "get pads from op failed");
        return FAILED;
    };
    if (op.GetAttr("dilation", tbe_attr.dilation) != SUCCESS) {
        OP_LOGE("MaxPool", "get dilation from op failed");
        return FAILED;
    };
    if (op.GetAttr("trans_2d", tbe_attr.trans_2d) != SUCCESS) {
        OP_LOGW("MaxPool", "get trans_2d from op failed, use default.");
    };
    return SUCCESS;
}

static void GenAicpuOp(Operator& op, std::vector<int64_t> ksize, std::vector<int64_t> strides,
                       std::vector<int64_t> pads, std::string padding_mode, Operator& input, std::string ori_name)
{
    std::vector<int64_t> ksize_transpose = {ksize[0], ksize[2], ksize[3], ksize[1]};
    std::vector<int64_t> strides_transpose = {strides[0], strides[2], strides[3], strides[1]};
    auto transposeIn = op::TransposeD(ori_name + "_permuteIn").set_input_x(input).set_attr_perm({0, 2, 3, 1});

    std::vector<int32_t> pads_vector(8, 0);
    bool use_pad = false;
    for (size_t i = 0; i < pads.size(); i++) {
        pads_vector[i + 2] = static_cast<int32_t>(pads[i]);
        if (pads[i] != 0) {
            use_pad = true;
        }
    }
    if (use_pad) {
        int64_t len = pads_vector.size();
        std::vector<int64_t> dims_pad = {len};
        ge::Tensor pads_tensor = Vec2Tensor(pads_vector, dims_pad, ge::DT_INT32, ge::FORMAT_NHWC);
        auto paddings = op::Const(ori_name + "_paddings").set_attr_value(pads_tensor);

        float tmp_const = -65504.0f;
        ge::Tensor scalar_const_value = CreateScalar(tmp_const, ge::DT_FLOAT, ge::FORMAT_NHWC);
        auto constant_values = op::Const(ori_name + "_constant_values").set_attr_value(scalar_const_value);

        auto padV2 = op::PadV2(ori_name + "_PadV2")
                         .set_input_x(transposeIn)
                         .set_input_paddings(paddings)
                         .set_input_constant_values(constant_values);

        op = op::MaxPool(ori_name + "_MaxPool")
                 .set_input_x(padV2)
                 .set_attr_ksize(ksize_transpose)
                 .set_attr_strides(strides_transpose)
                 .set_attr_padding(padding_mode)
                 .set_attr_data_format("NHWC");
    } else {
        op = op::MaxPool(ori_name + "_MaxPool")
                 .set_input_x(transposeIn)
                 .set_attr_ksize(ksize_transpose)
                 .set_attr_strides(strides_transpose)
                 .set_attr_padding(padding_mode)
                 .set_attr_data_format("NHWC");
    }
}

static Status UpdateFormat(Operator& op, Format format)
{
    ge::TensorDesc orgTensorX = op.GetInputDesc("x");
    orgTensorX.SetOriginFormat(format);
    orgTensorX.SetFormat(format);
    auto ret = op.UpdateInputDesc("x", orgTensorX);
    if (ret != ge::GRAPH_SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "update input x format failed.");
        return FAILED;
    }
    OP_LOGD(GetOpName(op).c_str(), "update input x format success, now is %d", op.GetInputDesc("x").GetFormat());

    ge::TensorDesc orgTensorY = op.GetOutputDesc("y");
    orgTensorY.SetOriginFormat(format);
    orgTensorY.SetFormat(format);
    ret = op.UpdateOutputDesc("y", orgTensorY);
    if (ret != ge::GRAPH_SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "update output y format failed.");
        return FAILED;
    }
    OP_LOGD(GetOpName(op).c_str(), "update output y format success, now is %d", op.GetOutputDesc("y").GetFormat());
    return SUCCESS;
}

static Status ParseOpToGraphMaxPool(const Operator& op, Graph& graph)
{
    std::string ori_name;
    if (op.GetAttr("name", ori_name) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get name from op failed.");
        return FAILED;
    }

    int dims = 0;
    if (op.GetAttr("dims", dims) != SUCCESS) {
        OP_LOGE("MaxPool", "get dims from op failed");
        return FAILED;
    }
    TbeAttr tbe_attr;
    if (UpdateTbeAttrFromOp(op, tbe_attr, dims) != SUCCESS) {
        return FAILED;
    }

    ge::Operator data0 = op::Data(ori_name + "_data0").set_attr_index(0);
    std::vector<Operator> inputs{data0};
    std::vector<std::pair<Operator, std::vector<size_t>>> outputs;

    if (dims == 2) {
        if (tbe_attr.trans_2d) {
            ge::Operator::OpListInt axes = {3};
            data0 = op::Unsqueeze(ori_name + "_UnsqueezeX").set_input_x(data0).set_attr_axes(axes);
        }
        bool isBigKernel = tbe_attr.ksize[2] * tbe_attr.ksize[3] > 255 ||
                           (tbe_attr.strides[2] > 63 || tbe_attr.strides[3] > 63);
        if (!IsRegBasePlatform() && isBigKernel) {
            Operator aicpu_op;
            GenAicpuOp(aicpu_op, tbe_attr.ksize, tbe_attr.strides, tbe_attr.pads, "VALID", data0, ori_name);

            if (UpdateFormat(aicpu_op, ge::FORMAT_NHWC) != SUCCESS) {
                return FAILED;
            }
            ge::Operator transposeOut = op::TransposeD(ori_name + "_permuteOut")
                                            .set_input_x(aicpu_op)
                                            .set_attr_perm({0, 3, 1, 2});
            if (tbe_attr.trans_2d) {
                ge::Operator::OpListInt axis = {3};
                transposeOut = op::Squeeze(ori_name + "_SqueezeTranspose")
                                   .set_input_x(transposeOut)
                                   .set_attr_axis(axis);
            }
            ge::TensorDesc orgTensorY = transposeOut.GetOutputDesc("y");
            orgTensorY.SetOriginFormat(ge::FORMAT_NCHW);
            orgTensorY.SetFormat(ge::FORMAT_NCHW);
            auto ret = transposeOut.UpdateOutputDesc("y", orgTensorY);
            if (ret != ge::GRAPH_SUCCESS) {
                OP_LOGE(transposeOut.GetName().c_str(), "update output y format failed.");
                return FAILED;
            }
            OP_LOGD(transposeOut.GetName().c_str(), "update output y format success, now is %d",
                    transposeOut.GetOutputDesc("y").GetFormat());
            outputs.emplace_back(transposeOut, std::vector<std::size_t>{0});
        } else {
            ge::Operator maxpoolv3 = op::MaxPoolV3(ori_name + "_MaxPoolV3")
                                         .set_input_x(data0)
                                         .set_attr_ksize(tbe_attr.ksize)
                                         .set_attr_strides(tbe_attr.strides)
                                         .set_attr_padding_mode(tbe_attr.padding_mode)
                                         .set_attr_pads(tbe_attr.pads)
                                         .set_attr_ceil_mode(tbe_attr.ceil_mode == 1)
                                         .set_attr_data_format("NCHW");
            if (tbe_attr.trans_2d) {
                ge::Operator::OpListInt axis = {3};
                maxpoolv3 = op::Squeeze(ori_name + "_SqueezeMaxpoolv3").set_input_x(maxpoolv3).set_attr_axis(axis);
            }
            if (UpdateFormat(maxpoolv3, ge::FORMAT_NCHW) != SUCCESS) {
                return FAILED;
            }
            outputs.emplace_back(maxpoolv3, std::vector<std::size_t>{0});
        }
    } else {
        auto maxpool3d = op::MaxPool3D(ori_name + "_MaxPool3D")
                             .set_input_x(data0)
                             .set_attr_ksize(tbe_attr.ksize)
                             .set_attr_strides(tbe_attr.strides)
                             .set_attr_padding(tbe_attr.padding_mode)
                             .set_attr_pads(tbe_attr.pads)
                             .set_attr_dilation(tbe_attr.dilation)
                             .set_attr_ceil_mode(tbe_attr.ceil_mode)
                             .set_attr_data_format("NCDHW");
        if (UpdateFormat(maxpool3d, ge::FORMAT_NCDHW) != SUCCESS) {
            return FAILED;
        }

        outputs.emplace_back(maxpool3d, std::vector<std::size_t>{0});
    }

    graph.SetInputs(inputs).SetOutputs(outputs);
    return SUCCESS;
}

REGISTER_CUSTOM_OP("PartitionedCall")
    .FrameworkType(ONNX)
    .OriginOpType({"ai.onnx::8::MaxPool", "ai.onnx::9::MaxPool", "ai.onnx::10::MaxPool", "ai.onnx::11::MaxPool",
                   "ai.onnx::12::MaxPool", "ai.onnx::13::MaxPool", "ai.onnx::14::MaxPool", "ai.onnx::15::MaxPool",
                   "ai.onnx::16::MaxPool", "ai.onnx::17::MaxPool", "ai.onnx::18::MaxPool"})
    .ParseParamsByOperatorFn(ParseParamsMaxPool)
    .ParseOpToGraphFn(ParseOpToGraphMaxPool)
    .ImplyType(ImplyType::TVM);
} // namespace domi
