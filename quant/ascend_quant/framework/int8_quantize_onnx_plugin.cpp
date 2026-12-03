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

static const int32_t ATTR_TYPE_FLOAT = 1;
static const int32_t ATTR_TYPE_INT = 2;

static Status ParseParamsInt8Quantize(const ge::Operator& op_src, ge::Operator& op_dest)
{
    float scale = 0.0;
    float offset = 0.0;
    bool sqrt_mode = false;
    std::string round_mode = "Round";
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
                    const std::string attr_name = attr.value("name", "");
                    // 属性 type 与声明不符（Y_scale 非 FLOAT / Y_zero_point 非 INT）时按缺失处理，保留已有值
                    const int32_t attr_type = attr.contains("type") ? attr["type"].get<int32_t>() : 0;
                    if (attr_name == "Y_scale" && attr_type == ATTR_TYPE_FLOAT) {
                        if (attr.contains("f")) {
                            std::string scale_str = attr["f"];
                            if (!StrToFloat(scale_str, scale)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid Y_scale value: %s", scale_str.c_str());
                                return FAILED;
                            }
                        } else {
                            // GE 序列化 float 属性时会省略值为 0 的 "f" 字段，
                            // 此时 scale 实际值为 0，不能用默认值兜底。
                            scale = 0.0f;
                        }
                    } else if (attr_name == "Y_zero_point" && attr_type == ATTR_TYPE_INT) {
                        // GE 序列化 int 属性时会省略值为 0 的 "i" 字段，此时 offset 实际值为 0。
                        offset = static_cast<float>(attr.contains("i") ? attr["i"].get<int64_t>() : 0);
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
    op_dest.SetAttr("sqrt_mode", sqrt_mode);
    op_dest.SetAttr("round_mode", round_mode);

    for (size_t i = 0; i < op_dest.GetInputsSize(); i++) {
        auto tensor = op_dest.GetInputDesc(i);
        tensor.SetOriginFormat(ge::FORMAT_NCHW);
        tensor.SetFormat(ge::FORMAT_NCHW);
        auto ret_x = op_dest.UpdateInputDesc(i, tensor);
        if (ret_x != ge::GRAPH_SUCCESS) {
            OP_LOGE("Int8Quantize", "update input format failed.");
            return FAILED;
        }
    }
    for (size_t i = 0; i < op_dest.GetOutputsSize(); i++) {
        auto tensor = op_dest.GetOutputDesc(i);
        tensor.SetOriginFormat(ge::FORMAT_NCHW);
        tensor.SetFormat(ge::FORMAT_NCHW);
        auto ret_y = op_dest.UpdateOutputDesc(i, tensor);
        if (ret_y != ge::GRAPH_SUCCESS) {
            OP_LOGE("Int8Quantize", "update output format failed.");
            return FAILED;
        }
    }

    return SUCCESS;
}

// register AscendQuant op info to GE
REGISTER_CUSTOM_OP("AscendQuant")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::Int8Quantize"), ge::AscendString("ai.onnx::9::Int8Quantize"),
                   ge::AscendString("ai.onnx::10::Int8Quantize"), ge::AscendString("ai.onnx::11::Int8Quantize"),
                   ge::AscendString("ai.onnx::12::Int8Quantize"), ge::AscendString("ai.onnx::13::Int8Quantize"),
                   ge::AscendString("ai.onnx::14::Int8Quantize"), ge::AscendString("ai.onnx::15::Int8Quantize"),
                   ge::AscendString("ai.onnx::16::Int8Quantize")})
    .ParseParamsByOperatorFn(ParseParamsInt8Quantize)
    .ImplyType(ImplyType::TVM);
} // namespace domi
