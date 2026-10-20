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

static Status ParseParamsAscendAntiQuant(const ge::Operator& op_src, ge::Operator& op_dest)
{
    float scale = 0.0;
    bool scale_found = false;
    float offset = 0.0;
    bool offset_found = false;
    int dtype = 0; // DT_FLOAT
    bool dtype_found = false;
    bool sqrt_mode = false;
    bool sqrt_found = false;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.is_object() && attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (json& attr : attrs["attribute"]) {
                    if (!attr.is_object()) {
                        continue;
                    }
                    std::string attr_name = attr.value("name", "");
                    if (!scale_found && attr_name == "scale" && attr.value("type", 0) == 1) {
                        if (attr.contains("f")) {
                            if (!JsonValToFloat(attr["f"], scale)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid scale value");
                                return FAILED;
                            }
                        } else {
                            scale = 0.0f;
                        }
                        scale_found = true;
                    } else if (!offset_found && attr_name == "offset" && attr.value("type", 0) == 1) {
                        if (attr.contains("f")) {
                            if (!JsonValToFloat(attr["f"], offset)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid offset value");
                                return FAILED;
                            }
                        } else {
                            offset = 0.0f;
                        }
                        offset = offset * (-1);
                        offset_found = true;
                    } else if (!dtype_found && attr_name == "dtype" && attr.value("type", 0) == 2) {
                        dtype = static_cast<int>(attr.value("i", static_cast<int64_t>(0)));
                        dtype_found = true;
                    } else if (!sqrt_found && attr_name == "sqrt_mode" &&
                               attr.value("i", static_cast<int64_t>(0)) != 0) {
                        sqrt_mode = true;
                        sqrt_found = true;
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
    op_dest.SetAttr("scale", scale);
    op_dest.SetAttr("offset", offset);
    op_dest.SetAttr("dtype", dtype);
    op_dest.SetAttr("sqrt_mode", sqrt_mode);
    return SUCCESS;
}

// register AscendAntiQuant op info to GE
REGISTER_CUSTOM_OP("AscendAntiQuant")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::AscendAntiQuant"), ge::AscendString("ai.onnx::9::AscendAntiQuant"),
                   ge::AscendString("ai.onnx::10::AscendAntiQuant"), ge::AscendString("ai.onnx::11::AscendAntiQuant"),
                   ge::AscendString("ai.onnx::12::AscendAntiQuant"), ge::AscendString("ai.onnx::13::AscendAntiQuant"),
                   ge::AscendString("ai.onnx::14::AscendAntiQuant"), ge::AscendString("ai.onnx::15::AscendAntiQuant"),
                   ge::AscendString("ai.onnx::16::AscendAntiQuant"), ge::AscendString("ai.onnx::17::AscendAntiQuant"),
                   ge::AscendString("ai.onnx::18::AscendAntiQuant"), ge::AscendString("ai.onnx::19::AscendAntiQuant"),
                   ge::AscendString("ai.onnx::20::AscendAntiQuant"), ge::AscendString("ai.onnx::21::AscendAntiQuant"),
                   ge::AscendString("ai.onnx::22::AscendAntiQuant")})
    .ParseParamsByOperatorFn(ParseParamsAscendAntiQuant)
    .ImplyType(ImplyType::TVM);
} // namespace domi
