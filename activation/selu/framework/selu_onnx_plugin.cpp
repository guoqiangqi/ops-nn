/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file selu_plugin.cpp
 * \brief
 */

#include <cmath>
#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"

namespace domi {
using json = nlohmann::json;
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
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (const auto& attr : attrs["attribute"]) {
                    if (attr.value("type", 0) != 1) {
                        continue;
                    }
                    const std::string name = attr.value("name", "");
                    float* target = name == "alpha" ? &alpha : name == "gamma" ? &gamma : nullptr;
                    if (target == nullptr) {
                        continue;
                    }
                    *target = 0.0f;
                    if (attr.contains("f")) {
                        const std::string value = attr["f"];
                        if (!StrToFloat(value, *target)) {
                            OP_LOGE(GetOpName(op_dest).c_str(), "invalid %s value: %s", name.c_str(), value.c_str());
                            return FAILED;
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
