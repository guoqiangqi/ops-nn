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

static Status ParseParamsNPUAscendQuantV2(const ge::Operator& opSrc, ge::Operator& opDest)
{
    ge::AscendString attrs_string;
    if (opSrc.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            const json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (const auto& attr : attrs["attribute"]) {
                    if (attr.value("type", 0) != 2) {
                        continue;
                    }
                    const std::string name = attr.value("name", "");
                    if (name == "axis") {
                        opDest.SetAttr("axis", attr.value("i", 0));
                    } else if (name == "dtype") {
                        opDest.SetAttr("dtype", attr.value("i", 0));
                    }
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
