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

static Status ParseParamsAscendRequantS16(const ge::Operator& op_src, ge::Operator& op_dest)
{
    bool dual_output = false;
    bool relu_flag = false;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            const char* attrs_cstr = attrs_string.GetString();
            if (attrs_cstr == nullptr) {
                return FAILED;
            }
            json attrs = json::parse(attrs_cstr);
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                // 不做 type 校验，只按属性名命中且 i 非 0 置位，命中即结束该属性扫描
                for (json& attr : attrs["attribute"]) {
                    if (!attr.is_object()) {
                        continue;
                    }
                    if (attr.value("name", "") == "dual_output" && attr.contains("i") &&
                        attr["i"].get<int64_t>() != 0) {
                        dual_output = true;
                        break;
                    }
                }
                for (json& attr : attrs["attribute"]) {
                    if (!attr.is_object()) {
                        continue;
                    }
                    if (attr.value("name", "") == "relu_flag" && attr.contains("i") && attr["i"].get<int64_t>() != 0) {
                        relu_flag = true;
                        break;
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

    op_dest.SetAttr("dual_output", dual_output);
    op_dest.SetAttr("relu_flag", relu_flag);

    return SUCCESS;
}

// register AscendRequantS16 op info to GE
REGISTER_CUSTOM_OP("AscendRequantS16")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::AscendRequantS16"), ge::AscendString("ai.onnx::9::AscendRequantS16"),
                   ge::AscendString("ai.onnx::10::AscendRequantS16"), ge::AscendString("ai.onnx::11::AscendRequantS16"),
                   ge::AscendString("ai.onnx::12::AscendRequantS16"), ge::AscendString("ai.onnx::13::AscendRequantS16"),
                   ge::AscendString("ai.onnx::14::AscendRequantS16"), ge::AscendString("ai.onnx::15::AscendRequantS16"),
                   ge::AscendString("ai.onnx::16::AscendRequantS16"), ge::AscendString("ai.onnx::17::AscendRequantS16"),
                   ge::AscendString("ai.onnx::18::AscendRequantS16"), ge::AscendString("ai.onnx::19::AscendRequantS16"),
                   ge::AscendString("ai.onnx::20::AscendRequantS16"), ge::AscendString("ai.onnx::21::AscendRequantS16"),
                   ge::AscendString("ai.onnx::22::AscendRequantS16")})
    .ParseParamsByOperatorFn(ParseParamsAscendRequantS16)
    .ImplyType(ImplyType::TVM);
} // namespace domi
