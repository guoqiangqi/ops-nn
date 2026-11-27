/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file scatter_elements_plugin.cc
 * \brief
 */

#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"

namespace domi {
using json = nlohmann::json;

static const int32_t ATTR_TYPE_STRING = 3;

static Status ParseParamsScatterElements(const ge::Operator& op_src, ge::Operator& op_dest)
{
    int axis = 0;
    std::string reduction = "none";
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            const char* attrs_cstr = attrs_string.GetString();
            if (attrs_cstr == nullptr) {
                return FAILED;
            }
            json attrs = json::parse(attrs_cstr);
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                // axis：不做 type 校验、无 break，同名属性重复出现时后出现者生效
                for (json& attr : attrs["attribute"]) {
                    if (!attr.is_object()) {
                        continue;
                    }
                    if (attr.value("name", "") == "axis") {
                        // GE 序列化 attr 时会省略值为 0 的 "i" 字段，此时取值为 0，不回落默认值
                        axis = attr.contains("i") ? static_cast<int>(attr["i"].get<int64_t>()) : 0;
                    }
                }
                // reduction：有 type 校验且首个合法属性生效（break）
                for (json& attr : attrs["attribute"]) {
                    if (!attr.is_object()) {
                        continue;
                    }
                    const int32_t attr_type = attr.contains("type") ? attr["type"].get<int32_t>() : 0;
                    if (attr.value("name", "") == "reduction" && attr_type == ATTR_TYPE_STRING) {
                        // GE 序列化 attr 时会省略空串的 "s" 字段，此时 reduction 实际值为 ""，
                        // 不能用默认值 "none" 兜底。
                        reduction = attr.contains("s") ? attr["s"].get<std::string>() : std::string();
                        break;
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
    op_dest.SetAttr("axis", axis);
    op_dest.SetAttr("reduction", reduction);
    return SUCCESS;
}

// register Add op info to GE
REGISTER_CUSTOM_OP("ScatterElements")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::11::ScatterElements"), ge::AscendString("ai.onnx::12::ScatterElements"),
                   ge::AscendString("ai.onnx::13::ScatterElements"), ge::AscendString("ai.onnx::14::ScatterElements"),
                   ge::AscendString("ai.onnx::15::ScatterElements"), ge::AscendString("ai.onnx::16::ScatterElements"),
                   ge::AscendString("ai.onnx::17::ScatterElements"), ge::AscendString("ai.onnx::18::ScatterElements"),
                   ge::AscendString("ai.onnx::9::Scatter"), ge::AscendString("ai.onnx::10::Scatter"),
                   ge::AscendString("ai.onnx::11::Scatter")})
    .ParseParamsByOperatorFn(ParseParamsScatterElements)
    .ImplyType(ImplyType::TVM);
} // namespace domi
