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
 * \file moving_sum_with_sigmoid.cc
 * \brief
 */
#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"

namespace domi {
using json = nlohmann::json;

static Status ParseParamsMovingSumWithSigmoid(const ge::Operator& op_src, ge::Operator& op_dest)
{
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
                    // 仅按属性名命中，不做 type 校验
                    if (attr.value("name", "") == "ksize") {
                        // GE 序列化 int 属性时会省略值为 0 的 "i" 字段，此时 ksize 实际值为 0，不落回默认值
                        int64_t ksize_value = attr.contains("i") ? attr["i"].get<int64_t>() : 0;
                        op_dest.SetAttr("ksize", ksize_value);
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

REGISTER_CUSTOM_OP("MovingSumWithSigmoid")
    .FrameworkType(ONNX)
    .OriginOpType(
        {ge::AscendString("ai.onnx::8::MovingSumWithSigmoid"), ge::AscendString("ai.onnx::9::MovingSumWithSigmoid"),
         ge::AscendString("ai.onnx::10::MovingSumWithSigmoid"), ge::AscendString("ai.onnx::11::MovingSumWithSigmoid"),
         ge::AscendString("ai.onnx::12::MovingSumWithSigmoid"), ge::AscendString("ai.onnx::13::MovingSumWithSigmoid"),
         ge::AscendString("ai.onnx::14::MovingSumWithSigmoid"), ge::AscendString("ai.onnx::15::MovingSumWithSigmoid"),
         ge::AscendString("ai.onnx::16::MovingSumWithSigmoid")})
    .ParseParamsByOperatorFn(ParseParamsMovingSumWithSigmoid)
    .ImplyType(ImplyType::TVM);
} // namespace domi
