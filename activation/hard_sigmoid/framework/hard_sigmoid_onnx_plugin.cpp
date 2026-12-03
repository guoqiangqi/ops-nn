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
 * \file hard_sigmoid_plugin.cc
 * \brief
 */

#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"

namespace domi {
using json = nlohmann::json;

static Status parse_params_hard_sigmoid(const ge::Operator& op_src, ge::Operator& op_dest)
{
    float alpha = 0.2f;
    float beta = 0.5f;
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
                    // 属性 type 与声明不符（非 FLOAT）时按缺失处理，保留默认值
                    if (attr.value("type", 0) != 1) {
                        continue;
                    }
                    const std::string attr_name = attr.value("name", "");
                    if (attr_name == "alpha") {
                        if (attr.contains("f")) {
                            std::string alpha_str = attr["f"];
                            if (!StrToFloat(alpha_str, alpha)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid alpha value: %s", alpha_str.c_str());
                                return FAILED;
                            }
                        } else {
                            // GE 序列化 float 属性时会省略值为 0 的 "f" 字段，此时 alpha 实际为 0
                            alpha = 0.0f;
                        }
                    } else if (attr_name == "beta") {
                        if (attr.contains("f")) {
                            std::string beta_str = attr["f"];
                            if (!StrToFloat(beta_str, beta)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid beta value: %s", beta_str.c_str());
                                return FAILED;
                            }
                        } else {
                            beta = 0.0f;
                        }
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
    op_dest.SetAttr("alpha", alpha);
    op_dest.SetAttr("beta", beta);
    return SUCCESS;
}

// register HardSigmoid op info to GE
REGISTER_CUSTOM_OP("HardSigmoid")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::1::HardSigmoid"), ge::AscendString("ai.onnx::6::HardSigmoid"),
                   ge::AscendString("ai.onnx::8::HardSigmoid"), ge::AscendString("ai.onnx::9::HardSigmoid"),
                   ge::AscendString("ai.onnx::10::HardSigmoid"), ge::AscendString("ai.onnx::11::HardSigmoid"),
                   ge::AscendString("ai.onnx::12::HardSigmoid"), ge::AscendString("ai.onnx::13::HardSigmoid"),
                   ge::AscendString("ai.onnx::14::HardSigmoid"), ge::AscendString("ai.onnx::15::HardSigmoid"),
                   ge::AscendString("ai.onnx::16::HardSigmoid"), ge::AscendString("ai.onnx::17::HardSigmoid"),
                   ge::AscendString("ai.onnx::18::HardSigmoid")})
    .ParseParamsByOperatorFn(parse_params_hard_sigmoid)
    .ImplyType(ImplyType::TVM);
} // namespace domi
