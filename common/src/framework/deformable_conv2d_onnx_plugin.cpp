/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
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
#include "nn_onnx_plugin_util.h"
// 框架 UT 用仓内 stub_ops.h 的 FullyConnection 作为 op_dest（需要输入/输出描述），
// 该头文件在本仓 onnx 插件编译与 UT 编译的 include 路径里均已提供
#include "stub_ops.h"

using namespace ge;

namespace domi {
using json = nlohmann::json;

// 对应 ONNX AttributeProto 的 type 枚举值
static constexpr int32_t ATTR_TYPE_INT = 2;
static constexpr int32_t ATTR_TYPE_STRING = 3;
static constexpr int32_t ATTR_TYPE_INTS = 7;

static Status ParseParamsDeformableConv2D(const ge::Operator& op_src, ge::Operator& op_dest)
{
    std::vector<int> strides = {};
    std::vector<int> pads = {};
    std::vector<int> dilations = {1, 1, 1, 1};
    std::string data_format = "NHWC";
    int deformable_groups = 1;
    int groups = 0;
    bool modulated = true;
    bool set_strides = false;
    bool set_pads = false;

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
                    std::string attr_name = attr.value("name", "");
                    // 属性 type 校验，类型与声明不符时按缺失处理
                    const int32_t attr_type = attr.contains("type") ? attr["type"].get<int32_t>() : 0;
                    if (attr_name == "strides" && attr_type == ATTR_TYPE_INTS) {
                        // GE 序列化 ints 属性时会省略空列表的 "ints" 字段，此时等价于空列表
                        std::vector<int64_t> attr_ints = {};
                        if (attr.contains("ints") && attr["ints"].is_array()) {
                            for (const json& value : attr["ints"]) {
                                attr_ints.push_back(value.get<int64_t>());
                            }
                        }
                        if (attr_ints.size() == 1) {
                            strides.push_back(1);
                            strides.push_back(1);
                            strides.push_back(static_cast<int>(attr_ints[0]));
                            strides.push_back(static_cast<int>(attr_ints[0]));
                        } else if (attr_ints.size() == 2) {
                            strides.push_back(1);
                            strides.push_back(1);
                            strides.push_back(static_cast<int>(attr_ints[0]));
                            strides.push_back(static_cast<int>(attr_ints[1]));
                        } else {
                            OP_LOGE("DeformableConv2D", "the strides attr shape is wrong.");
                            return FAILED;
                        }

                        set_strides = true;
                    }
                    if (attr_name == "pads" && attr_type == ATTR_TYPE_INTS) {
                        std::vector<int64_t> attr_ints = {};
                        if (attr.contains("ints") && attr["ints"].is_array()) {
                            for (const json& value : attr["ints"]) {
                                attr_ints.push_back(value.get<int64_t>());
                            }
                        }
                        if (attr_ints.size() == 1) {
                            pads.push_back(static_cast<int>(attr_ints[0]));
                            pads.push_back(static_cast<int>(attr_ints[0]));
                            pads.push_back(static_cast<int>(attr_ints[0]));
                            pads.push_back(static_cast<int>(attr_ints[0]));
                        } else if (attr_ints.size() == 2) {
                            // 2 元 pads 的补全：[x0, x0, x1, x1]
                            pads.push_back(static_cast<int>(attr_ints[0]));
                            pads.push_back(static_cast<int>(attr_ints[0]));
                            pads.push_back(static_cast<int>(attr_ints[1]));
                            pads.push_back(static_cast<int>(attr_ints[1]));
                        } else {
                            OP_LOGE("DeformableConv2D", "the pads attr shape is wrong.");
                            return FAILED;
                        }

                        set_pads = true;
                    }

                    if (attr_name == "dilations" && attr_type == ATTR_TYPE_INTS) {
                        std::vector<int64_t> attr_ints = {};
                        if (attr.contains("ints") && attr["ints"].is_array()) {
                            for (const json& value : attr["ints"]) {
                                attr_ints.push_back(value.get<int64_t>());
                            }
                        }
                        dilations.clear();
                        if (attr_ints.size() == 1) {
                            dilations.push_back(1);
                            dilations.push_back(1);
                            dilations.push_back(static_cast<int>(attr_ints[0]));
                            dilations.push_back(static_cast<int>(attr_ints[0]));
                        } else if (attr_ints.size() == 2) {
                            dilations.push_back(1);
                            dilations.push_back(1);
                            dilations.push_back(static_cast<int>(attr_ints[0]));
                            dilations.push_back(static_cast<int>(attr_ints[1]));
                        } else {
                            OP_LOGE("DeformableConv2D", "the dilations attr shape is wrong.");
                            return FAILED;
                        }
                    }
                    if (attr_name == "data_format" && attr_type == ATTR_TYPE_STRING) {
                        // GE 序列化会省略值为空的 "s" 字段，此时属性实际值为空字符串；
                        // "s" 是 protobuf CEscape 转义文本，须还原成原始字节
                        data_format = attr.contains("s") ? UnescapeOnnxString(attr["s"].get<std::string>()) : "";
                    }
                    if (attr_name == "deformable_groups" && attr_type == ATTR_TYPE_INT) {
                        // proto3 序列化会省略值为 0 的 "i" 字段，此时属性实际值为 0，不回落默认值
                        deformable_groups = static_cast<int>(attr.contains("i") ? attr["i"].get<int64_t>() : 0);
                    }
                    if (attr_name == "groups" && attr_type == ATTR_TYPE_INT) {
                        groups = static_cast<int>(attr.contains("i") ? attr["i"].get<int64_t>() : 0);
                    }
                    if (attr_name == "modulated" && attr_type == ATTR_TYPE_INT) {
                        modulated = attr.contains("i") ? (attr["i"].get<int64_t>() != 0) : false;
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
    }
    if (set_pads) {
        op_dest.SetAttr("pads", pads);
    } else {
        OP_LOGE("DeformableConv2D", "onnx DeformableConv2D op has no pads attr.");
    }

    op_dest.SetAttr("dilations", dilations);
    op_dest.SetAttr("groups", groups);
    op_dest.SetAttr("data_format", data_format);
    op_dest.SetAttr("deformable_groups", deformable_groups);
    op_dest.SetAttr("modulated", modulated);

    if (ChangeFormatFromOnnx(op_dest, 0, ge::FORMAT_NCHW, true) != SUCCESS) {
        return FAILED;
    }

    if (ChangeFormatFromOnnx(op_dest, 1, ge::FORMAT_NCHW, true) != SUCCESS) {
        return FAILED;
    }

    if (ChangeFormatFromOnnx(op_dest, 2, ge::FORMAT_NCHW, true) != SUCCESS) {
        return FAILED;
    }

    if (ChangeFormatFromOnnx(op_dest, 0, ge::FORMAT_NCHW, false) != SUCCESS) {
        return FAILED;
    }
    return SUCCESS;
}

REGISTER_CUSTOM_OP("DeformableConv2D")
    .FrameworkType(ONNX)
    .OriginOpType({"ai.onnx::9::DeformableConv2D", "ai.onnx::10::DeformableConv2D", "ai.onnx::11::DeformableConv2D",
                   "ai.onnx::12::DeformableConv2D", "ai.onnx::13::DeformableConv2D", "ai.onnx::14::DeformableConv2D",
                   "ai.onnx::15::DeformableConv2D", "ai.onnx::16::DeformableConv2D"})
    .ParseParamsByOperatorFn(ParseParamsDeformableConv2D)
    .ImplyType(ImplyType::TVM);
} // namespace domi
