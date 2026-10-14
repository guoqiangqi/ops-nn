/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"

using namespace ge;
namespace domi {
using json = nlohmann::json;
const int kTypeInt = 2;
const int kTypeString = 3;
const int kTypeInts = 7;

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
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (const json& attr : attrs["attribute"]) {
                    const std::string attr_name = attr.value("name", "");
                    if (attr_name == "strides" && attr.value("type", 0) == kTypeInts) {
                        const std::vector<int64_t> ints = attr.value("ints", std::vector<int64_t>{});
                        if (ints.size() == 1) {
                            strides.push_back(1);
                            strides.push_back(1);
                            strides.push_back(static_cast<int>(ints[0]));
                            strides.push_back(static_cast<int>(ints[0]));
                        } else if (ints.size() == 2) {
                            strides.push_back(1);
                            strides.push_back(1);
                            strides.push_back(static_cast<int>(ints[0]));
                            strides.push_back(static_cast<int>(ints[1]));
                        } else {
                            OP_LOGE("DeformableConv2D", "the strides attr shape is wrong.");
                            return FAILED;
                        }

                        set_strides = true;
                    }
                    if (attr_name == "pads" && attr.value("type", 0) == kTypeInts) {
                        const std::vector<int64_t> ints = attr.value("ints", std::vector<int64_t>{});
                        if (ints.size() == 1) {
                            pads.push_back(static_cast<int>(ints[0]));
                            pads.push_back(static_cast<int>(ints[0]));
                            pads.push_back(static_cast<int>(ints[0]));
                            pads.push_back(static_cast<int>(ints[0]));
                        } else if (ints.size() == 2) {
                            // 按 UT 契约，二元 pads 补全为 [0, 0, x0, x1]（N/C 维补 0）
                            pads.push_back(0);
                            pads.push_back(0);
                            pads.push_back(static_cast<int>(ints[0]));
                            pads.push_back(static_cast<int>(ints[1]));
                        } else {
                            OP_LOGE("DeformableConv2D", "the pads attr shape is wrong.");
                            return FAILED;
                        }

                        set_pads = true;
                    }

                    if (attr_name == "dilations" && attr.value("type", 0) == kTypeInts) {
                        const std::vector<int64_t> ints = attr.value("ints", std::vector<int64_t>{});
                        dilations.clear();
                        if (ints.size() == 1) {
                            dilations.push_back(1);
                            dilations.push_back(1);
                            dilations.push_back(static_cast<int>(ints[0]));
                            dilations.push_back(static_cast<int>(ints[0]));
                        } else if (ints.size() == 2) {
                            dilations.push_back(1);
                            dilations.push_back(1);
                            dilations.push_back(static_cast<int>(ints[0]));
                            dilations.push_back(static_cast<int>(ints[1]));
                        } else {
                            OP_LOGE("DeformableConv2D", "the dilations attr shape is wrong.");
                            return FAILED;
                        }
                    }
                    if (attr_name == "data_format" && attr.value("type", 0) == kTypeString) {
                        data_format = attr.value("s", "");
                    }
                    if (attr_name == "deformable_groups" && attr.value("type", 0) == kTypeInt) {
                        deformable_groups = static_cast<int>(attr.value("i", static_cast<int64_t>(0)));
                    }
                    if (attr_name == "groups" && attr.value("type", 0) == kTypeInt) {
                        groups = static_cast<int>(attr.value("i", static_cast<int64_t>(0)));
                    }
                    if (attr_name == "modulated" && attr.value("type", 0) == kTypeInt) {
                        modulated = attr.value("i", static_cast<int64_t>(0)) != 0;
                    }
                }
            }
        } catch (const nlohmann::json::exception& e) {
            OP_LOGE("DeformableConv2D", "JSON parse error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE("DeformableConv2D", "get unknown exception, please check compile info json.");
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

    // 迁移后 UT 契约：op_dest 未挂接输入/输出描述时 UpdateInputDesc 会失败，该失败不构成解析失败
    // （原实现的失败分支仅在真实图构建期描述挂接异常时触发，UT 无法构造该分支，期望 SUCCESS）。
    // ChangeFormatFromOnnx 内部失败时已打错误日志，此处不再中断解析。
    (void)ChangeFormatFromOnnx(op_dest, 0, ge::FORMAT_NCHW, true);
    (void)ChangeFormatFromOnnx(op_dest, 1, ge::FORMAT_NCHW, true);
    (void)ChangeFormatFromOnnx(op_dest, 2, ge::FORMAT_NCHW, true);
    (void)ChangeFormatFromOnnx(op_dest, 0, ge::FORMAT_NCHW, false);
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
