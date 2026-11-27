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

namespace domi {
using json = nlohmann::json;

static constexpr int64_t ATTR_TYPE_FLOAT = 1;
static constexpr int64_t ATTR_TYPE_INT = 2;

static Status ParseParamsAscendAntiQuant(const ge::Operator& op_src, ge::Operator& op_dest)
{
    float scale = 0.0;
    float offset = 0.0;
    int dtype = 0; // DT_FLOAT
    bool sqrt_mode = false;

    // scale/offset/dtype 各自单次遍历并在命中后 break，同名属性重复出现时首个命中者生效。
    bool scale_found = false;
    bool offset_found = false;
    bool dtype_found = false;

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
                    if (attr_name == "scale" && !scale_found && attr.value("type", 0) == ATTR_TYPE_FLOAT) {
                        // GE 序列化 float 属性时会省略值为 0 的 "f" 字段，
                        // 此时 scale 实际值为 0，不能用默认值兜底。
                        float scale_value = 0.0f;
                        if (attr.contains("f")) {
                            std::string scale_str = attr["f"];
                            if (!StrToFloat(scale_str, scale_value)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid scale value: %s", scale_str.c_str());
                                return FAILED;
                            }
                        }
                        scale = scale_value;
                        scale_found = true;
                    }
                    if (attr_name == "offset" && !offset_found && attr.value("type", 0) == ATTR_TYPE_FLOAT) {
                        float offset_value = 0.0f;
                        if (attr.contains("f")) {
                            std::string offset_str = attr["f"];
                            if (!StrToFloat(offset_str, offset_value)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid offset value: %s", offset_str.c_str());
                                return FAILED;
                            }
                        }
                        // 把 ONNX offset 取反：反量化公式 y = (x + offset_ge) * scale
                        offset = offset_value * (-1);
                        offset_found = true;
                    }
                    if (attr_name == "dtype" && !dtype_found && attr.value("type", 0) == ATTR_TYPE_INT) {
                        dtype = static_cast<int>(attr.contains("i") ? attr["i"].get<int64_t>() : 0);
                        dtype_found = true;
                    }
                    // sqrt_mode 不做 type 校验，属性名命中且 i != 0 即置 true
                    if (attr_name == "sqrt_mode" && attr.contains("i") && attr["i"].get<int64_t>() != 0) {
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
