/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/operator.h"
#include "nn_plugin_json.h"
#include "register/register.h"

namespace domi {

static Status ParseParamsAscendRequant(const ge::Operator& op_src, ge::Operator& op_dest)
{
    bool relu_flag = false;
    bool found = false;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.is_object() && attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (json& attr : attrs["attribute"]) {
                    if (!attr.is_object()) {
                        continue;
                    }
                    if (!found && attr.value("name", "") == "relu_flag" &&
                               attr.value("i", static_cast<int64_t>(0)) != 0) {
                        relu_flag = true;
                        found = true;
                    }
                }
            }
        } catch (const nlohmann::json::exception& e) {
            OP_LOGE(GetOpName(op_dest).c_str(), "JSON parse error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE(GetOpName(op_dest).c_str(), "get unknown exception, please check attribute json.");
            return FAILED;
        }
    }
    op_dest.SetAttr("relu_flag", relu_flag);
    return SUCCESS;
}

// register AscendRequant op info to GE
REGISTER_CUSTOM_OP("AscendRequant")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::AscendRequant"), ge::AscendString("ai.onnx::9::AscendRequant"),
                   ge::AscendString("ai.onnx::10::AscendRequant"), ge::AscendString("ai.onnx::11::AscendRequant"),
                   ge::AscendString("ai.onnx::12::AscendRequant"), ge::AscendString("ai.onnx::13::AscendRequant"),
                   ge::AscendString("ai.onnx::14::AscendRequant"), ge::AscendString("ai.onnx::15::AscendRequant"),
                   ge::AscendString("ai.onnx::16::AscendRequant"), ge::AscendString("ai.onnx::17::AscendRequant"),
                   ge::AscendString("ai.onnx::18::AscendRequant"), ge::AscendString("ai.onnx::19::AscendRequant"),
                   ge::AscendString("ai.onnx::20::AscendRequant"), ge::AscendString("ai.onnx::21::AscendRequant"),
                   ge::AscendString("ai.onnx::22::AscendRequant")})
    .ParseParamsByOperatorFn(ParseParamsAscendRequant)
    .ImplyType(ImplyType::TVM);
} // namespace domi
