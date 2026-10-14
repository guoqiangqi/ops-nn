/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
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
const int kTypeString = 3;

static Status ParseParamsScatterElements(const ge::Operator& op_src, ge::Operator& op_dest)
{
    int axis = 0;
    std::string reduction = "none";
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                // 迁移前 axis 循环不检查 type、无 break：任何名为 axis 的属性都参与，后者覆盖前者
                for (const json& attr : attrs["attribute"]) {
                    if (attr.value("name", "") == "axis") {
                        // GE 序列化 int 属性时会省略值为 0 的 "i" 字段，此时 axis 实际值为 0
                        axis = static_cast<int>(attr.value("i", static_cast<int64_t>(0)));
                    }
                }
                // 迁移前 reduction 循环检查 type==STRING 且命中即 break：首个合法属性生效
                for (const json& attr : attrs["attribute"]) {
                    if (attr.value("name", "") == "reduction" && attr.value("type", 0) == kTypeString) {
                        // GE 序列化 string 属性时会省略空串的 "s" 字段，此时 reduction 实际值为 ""
                        reduction = attr.value("s", "");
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
