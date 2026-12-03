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
 * \file gru_plugin.cpp
 * \brief
 */
#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"

namespace domi {
using json = nlohmann::json;

static const int32_t ATTR_TYPE_INT = 2;
static const int32_t ATTR_TYPE_STRING = 3;

static Status ParseParamsCommonGRU(const ge::Operator& op_src, ge::Operator& op_dest)
{
    int hidden_size = 0;
    bool direction_exist = false;
    std::string direction;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            const char* attrs_cstr = attrs_string.GetString();
            if (attrs_cstr == nullptr) {
                return FAILED;
            }
            json attrs = json::parse(attrs_cstr);
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                // 属性 type 与声明不符时按缺失处理；逐条覆盖、无 break，同名属性后者生效
                for (json& attr : attrs["attribute"]) {
                    if (!attr.is_object()) {
                        continue;
                    }
                    const std::string attr_name = attr.value("name", "");
                    const int32_t attr_type = attr.contains("type") ? attr["type"].get<int32_t>() : 0;
                    if (attr_name == "hidden_size" && attr_type == ATTR_TYPE_INT) {
                        // GE 序列化 int 属性时会省略值为 0 的 "i" 字段，此时取值为 0，不回落默认值
                        hidden_size = attr.contains("i") ? static_cast<int>(attr["i"].get<int64_t>()) : 0;
                    }
                    if (attr_name == "direction" && attr_type == ATTR_TYPE_STRING) {
                        // GE 序列化 string 属性时会省略空串的 "s" 字段，此时写出空串，而不是跳过该键
                        direction = attr.contains("s") ? attr["s"].get<std::string>() : std::string();
                        direction_exist = true;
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
    // hidden_size 始终写出（默认 0）；direction 仅在命中属性时写出，缺失时不落键
    op_dest.SetAttr("hidden_size", hidden_size);
    if (direction_exist) {
        op_dest.SetAttr("direction", direction);
    }
    return SUCCESS;
}

REGISTER_CUSTOM_OP("CommonGRU")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::GRU"), ge::AscendString("ai.onnx::9::GRU"),
                   ge::AscendString("ai.onnx::10::GRU"), ge::AscendString("ai.onnx::11::GRU"),
                   ge::AscendString("ai.onnx::12::GRU"), ge::AscendString("ai.onnx::13::GRU"),
                   ge::AscendString("ai.onnx::14::GRU"), ge::AscendString("ai.onnx::15::GRU"),
                   ge::AscendString("ai.onnx::16::GRU"), ge::AscendString("ai.onnx::17::GRU"),
                   ge::AscendString("ai.onnx::18::GRU")})
    .ParseParamsByOperatorFn(ParseParamsCommonGRU)
    .ImplyType(ImplyType::TVM);

} // namespace domi
