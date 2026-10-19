/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/operator.h"
#include "nn_plugin_json.h"
#include "register/register.h"

namespace domi {
static Status ParseParamsNpuGroupNormSilu(const ge::Operator& op_src, ge::Operator& op_dest)
{
    int group = 0;
    float eps = 0.00001;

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
                    if ((attr_name == "group" || attr_name == "num_groups") && attr.value("type", 0) == 2) {
                        group = static_cast<int>(attr.value("i", static_cast<int64_t>(0)));
                    } else if (attr_name == "eps" && attr.value("type", 0) == 1) {
                        if (attr.contains("f")) {
                            if (!JsonValToFloat(attr["f"], eps)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid eps value");
                                return FAILED;
                            }
                        } else {
                            eps = 0.0f;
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
    op_dest.SetAttr("num_groups", group);
    op_dest.SetAttr("eps", eps);
    return SUCCESS;
}

REGISTER_CUSTOM_OP("GroupNormSilu")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("npu::1::NPUGroupNormSilu"), ge::AscendString("ai.onnx::11::NPUGroupNormSilu"),
                   ge::AscendString("ai.onnx::12::NPUGroupNormSilu"), ge::AscendString("ai.onnx::13::NPUGroupNormSilu"),
                   ge::AscendString("ai.onnx::14::NPUGroupNormSilu"), ge::AscendString("ai.onnx::15::NPUGroupNormSilu"),
                   ge::AscendString("ai.onnx::16::NPUGroupNormSilu"), ge::AscendString("ai.onnx::17::NPUGroupNormSilu"),
                   ge::AscendString("ai.onnx::18::NPUGroupNormSilu")})
    .ParseParamsByOperatorFn(ParseParamsNpuGroupNormSilu)
    .ImplyType(ImplyType::TVM);
} // namespace domi
