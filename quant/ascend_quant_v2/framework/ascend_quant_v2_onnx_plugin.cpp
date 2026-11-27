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

// 对应 ONNX AttributeProto::INT
static constexpr int64_t ONNX_ATTRIBUTE_TYPE_INT = 2;

static Status ParseParamsNPUAscendQuantV2(const ge::Operator& opSrc, ge::Operator& opDest)
{
    ge::AscendString attrs_string;
    if (opSrc.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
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
                    if (attr_name != "axis" && attr_name != "dtype") {
                        continue;
                    }
                    // 属性 type 为 ONNX AttributeProto::INT 时才参与解析，类型不符按缺失处理
                    if (!attr.contains("type") || attr["type"].get<int64_t>() != ONNX_ATTRIBUTE_TYPE_INT) {
                        continue;
                    }
                    // proto3 序列化会省略值为 0 的 "i" 字段，此时属性实际值为 0
                    int64_t attr_value = attr.contains("i") ? attr["i"].get<int64_t>() : 0;
                    opDest.SetAttr(attr_name.c_str(), static_cast<int>(attr_value));
                }
            }
        } catch (const nlohmann::json::exception& e) {
            OP_LOGE(GetOpName(opDest).c_str(), "JSON parse error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE(GetOpName(opDest).c_str(), "get unknown exception, please check compile info json.");
            return FAILED;
        }
    }

    return SUCCESS;
}

REGISTER_CUSTOM_OP("AscendQuantV2")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("npu::1::NPUAscendQuantV2"), ge::AscendString("ai.onnx::11::NPUAscendQuantV2"),
                   ge::AscendString("ai.onnx::12::NPUAscendQuantV2"), ge::AscendString("ai.onnx::13::NPUAscendQuantV2"),
                   ge::AscendString("ai.onnx::14::NPUAscendQuantV2"), ge::AscendString("ai.onnx::15::NPUAscendQuantV2"),
                   ge::AscendString("ai.onnx::16::NPUAscendQuantV2"), ge::AscendString("ai.onnx::17::NPUAscendQuantV2"),
                   ge::AscendString("ai.onnx::18::NPUAscendQuantV2")})
    .ParseParamsByOperatorFn(ParseParamsNPUAscendQuantV2)
    .ImplyType(ImplyType::TVM);
} // namespace domi
