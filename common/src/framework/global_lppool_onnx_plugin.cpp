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

static Status ParseParamsGlobalLpPool(const ge::Operator& op_src, ge::Operator& op_dest)
{
    float p = 2;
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
                    // 遍历所有属性、不比较属性名、不校验 type，逐个覆盖 p，最后一个属性生效。
                    // GE 序列化会省略值为 0 的 "i" 字段，此时该属性取 0，不回落默认值 2。
                    p = static_cast<float>(attr.contains("i") ? attr["i"].get<int64_t>() : 0);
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
    op_dest.SetAttr("p", p);
    return SUCCESS;
}

// register Gemm op info to GE
REGISTER_CUSTOM_OP("GlobalLpPool")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::GlobalLpPool"), ge::AscendString("ai.onnx::9::GlobalLpPool"),
                   ge::AscendString("ai.onnx::10::GlobalLpPool"), ge::AscendString("ai.onnx::11::GlobalLpPool"),
                   ge::AscendString("ai.onnx::12::GlobalLpPool"), ge::AscendString("ai.onnx::13::GlobalLpPool"),
                   ge::AscendString("ai.onnx::14::GlobalLpPool"), ge::AscendString("ai.onnx::15::GlobalLpPool"),
                   ge::AscendString("ai.onnx::16::GlobalLpPool"), ge::AscendString("ai.onnx::17::GlobalLpPool"),
                   ge::AscendString("ai.onnx::18::GlobalLpPool")})
    .ParseParamsByOperatorFn(ParseParamsGlobalLpPool)
    .ImplyType(ImplyType::TVM);
} // namespace domi
