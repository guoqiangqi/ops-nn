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
static Status ParseParamsCelu(const ge::Operator& op_src, ge::Operator& op_dest)
{
    float alpha_value = 1.0;
    op_dest.SetAttr("alpha", alpha_value);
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
                    // 属性 type 与声明不符（非 FLOAT）时按缺失处理，不写 alpha1/alpha2
                    if (attr.value("type", 0) != 1) {
                        continue;
                    }
                    if (attr.value("name", "") == "alpha") {
                        if (attr.contains("f")) {
                            std::string alpha_str = attr["f"];
                            if (!StrToFloat(alpha_str, alpha_value)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid alpha value: %s", alpha_str.c_str());
                                return FAILED;
                            }
                        } else {
                            // GE 序列化 float 属性时会省略值为 0 的 "f" 字段，
                            // 此时 alpha 实际值为 0，不能用默认值 1.0 兜底。
                            alpha_value = 0.0f;
                        }
                        op_dest.SetAttr("alpha1", alpha_value);
                        op_dest.SetAttr("alpha2", alpha_value);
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
    return SUCCESS;
}
// register Celu op info to GE
REGISTER_CUSTOM_OP("Celu")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::Celu"), ge::AscendString("ai.onnx::9::Celu"),
                   ge::AscendString("ai.onnx::10::Celu"), ge::AscendString("ai.onnx::11::Celu"),
                   ge::AscendString("ai.onnx::12::Celu"), ge::AscendString("ai.onnx::13::Celu"),
                   ge::AscendString("ai.onnx::14::Celu"), ge::AscendString("ai.onnx::15::Celu"),
                   ge::AscendString("ai.onnx::16::Celu"), ge::AscendString("ai.onnx::17::Celu"),
                   ge::AscendString("ai.onnx::18::Celu")})
    .ParseParamsByOperatorFn(ParseParamsCelu)
    .ImplyType(ImplyType::TVM);
} // namespace domi
