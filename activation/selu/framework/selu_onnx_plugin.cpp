/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file selu_plugin.cpp
 * \brief
 */

#include <cmath>
#include "graph/operator.h"
#include "nn_plugin_json.h"
#include "register/register.h"

namespace domi {
static const float ALPHA_DEFAULT = 1.67326324235;
static const float GAMMA_DEFAULT = 1.05070098736;
static const float DIFF_ABS = 0.00001;
static Status ParseParamsSelu(const ge::Operator& op_src, ge::Operator& op_dest)
{
    float alpha = ALPHA_DEFAULT;
    float gamma = GAMMA_DEFAULT;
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
                    if (attr_name == "alpha" && attr.value("type", 0) == 1) {
                        if (attr.contains("f")) {
                            if (!JsonValToFloat(attr["f"], alpha)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid alpha value");
                                return FAILED;
                            }
                        } else {
                            alpha = 0.0f;
                        }
                    }
                    if (attr_name == "gamma" && attr.value("type", 0) == 1) {
                        if (attr.contains("f")) {
                            if (!JsonValToFloat(attr["f"], gamma)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid gamma value");
                                return FAILED;
                            }
                        } else {
                            gamma = 0.0f;
                        }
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
    if (fabs(alpha - ALPHA_DEFAULT) > DIFF_ABS || fabs(gamma - GAMMA_DEFAULT) > DIFF_ABS) {
        OP_LOGE(GetOpName(op_dest).c_str(), "the attr of alpha or gamma is not default. transform failed.");
        return FAILED;
    }

    return SUCCESS;
}

// register Add op info to GE
REGISTER_CUSTOM_OP("Selu")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::Selu"), ge::AscendString("ai.onnx::9::Selu"),
                   ge::AscendString("ai.onnx::10::Selu"), ge::AscendString("ai.onnx::11::Selu"),
                   ge::AscendString("ai.onnx::12::Selu"), ge::AscendString("ai.onnx::13::Selu"),
                   ge::AscendString("ai.onnx::14::Selu"), ge::AscendString("ai.onnx::15::Selu"),
                   ge::AscendString("ai.onnx::16::Selu"), ge::AscendString("ai.onnx::17::Selu"),
                   ge::AscendString("ai.onnx::18::Selu")})
    .ParseParamsByOperatorFn(ParseParamsSelu)
    .ImplyType(ImplyType::TVM);
} // namespace domi
