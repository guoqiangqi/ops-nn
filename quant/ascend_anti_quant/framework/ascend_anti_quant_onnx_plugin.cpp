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

namespace domi {
using json = nlohmann::json;

static constexpr int ONNX_ATTR_FLOAT = 1;
static constexpr int ONNX_ATTR_INT = 2;

static Status ParseParamsAscendAntiQuant(const ge::Operator& op_src, ge::Operator& op_dest)
{
    float scale = 0.0;
    float offset = 0.0;
    int dtype = 0; // DT_FLOAT
    bool sqrt_mode = false;
    bool scale_found = false;
    bool offset_found = false;
    bool dtype_found = false;
    bool sqrt_mode_found = false;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (json& attr : attrs["attribute"]) {
                    std::string attr_name = attr.value("name", "");
                    // 迁移前 scale/offset/dtype 各自独立遍历且命中即 break：首个同名命中生效
                    if (!scale_found && attr_name == "scale" && attr.value("type", 0) == ONNX_ATTR_FLOAT) {
                        scale_found = true;
                        if (attr.contains("f")) {
                            std::string scale_str = attr["f"];
                            if (!StrToFloat(scale_str, scale)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid scale value: %s", scale_str.c_str());
                                return FAILED;
                            }
                        } else {
                            scale = 0.0f; // GE 序列化省略 0 值 f 键，实际值为 0.0，不回退默认
                        }
                    } else if (!offset_found && attr_name == "offset" &&
                               attr.value("type", 0) == ONNX_ATTR_FLOAT) {
                        offset_found = true;
                        float offset_value = 0.0f;
                        if (attr.contains("f")) {
                            std::string offset_str = attr["f"];
                            if (!StrToFloat(offset_str, offset_value)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid offset value: %s", offset_str.c_str());
                                return FAILED;
                            }
                        } else {
                            offset_value = 0.0f;
                        }
                        offset = offset_value * (-1); // 迁移前把 ONNX offset 取反
                    } else if (!dtype_found && attr_name == "dtype" &&
                               attr.value("type", 0) == ONNX_ATTR_INT) {
                        dtype_found = true;
                        dtype = static_cast<int>(attr.contains("i") ? attr["i"].get<int64_t>() : 0);
                    } else if (!sqrt_mode_found && attr_name == "sqrt_mode" && attr.contains("i") &&
                               attr["i"].get<int64_t>() != 0) {
                        sqrt_mode_found = true;
                        sqrt_mode = true;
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
