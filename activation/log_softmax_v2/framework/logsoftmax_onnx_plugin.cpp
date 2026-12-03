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
static Status ParseParamsLogSoftmax(const ge::Operator& op_src, ge::Operator& op_dest)
{
    int axis = -1;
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
                    // 属性 type 与声明不符（非 INT）时按缺失处理，保留默认值
                    if (attr.value("type", 0) != 2) {
                        continue;
                    }
                    if (attr.value("name", "") == "axis") {
                        // GE 序列化 int 属性时会省略值为 0 的 "i" 字段，此时 axis 实际值为 0，
                        // 不能用默认值 -1 兜底。
                        axis = attr.contains("i") ? static_cast<int>(attr["i"].get<int64_t>()) : 0;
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
    std::vector<int> axes(1, axis);
    op_dest.SetAttr("axes", axes);
    return SUCCESS;
}

REGISTER_CUSTOM_OP("LogSoftmaxV2")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::LogSoftmax"), ge::AscendString("ai.onnx::9::LogSoftmax"),
                   ge::AscendString("ai.onnx::10::LogSoftmax"), ge::AscendString("ai.onnx::11::LogSoftmax"),
                   ge::AscendString("ai.onnx::12::LogSoftmax"), ge::AscendString("ai.onnx::13::LogSoftmax"),
                   ge::AscendString("ai.onnx::14::LogSoftmax"), ge::AscendString("ai.onnx::15::LogSoftmax"),
                   ge::AscendString("ai.onnx::16::LogSoftmax"), ge::AscendString("ai.onnx::17::LogSoftmax"),
                   ge::AscendString("ai.onnx::18::LogSoftmax")})
    .ParseParamsByOperatorFn(ParseParamsLogSoftmax)
    .ImplyType(ImplyType::TVM);
} // namespace domi
