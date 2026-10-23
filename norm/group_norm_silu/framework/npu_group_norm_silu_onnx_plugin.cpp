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
 * \file npu_group_norm_silu_plugin.cc
 * \brief
 */

#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"

namespace domi {
using json = nlohmann::json;
static Status ParseParamsNpuGroupNormSilu(const ge::Operator& op_src, ge::Operator& op_dest)
{
    int group = 0;
    float eps = 0.00001f;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            const json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (const auto& attr : attrs["attribute"]) {
                    const std::string name = attr.value("name", "");
                    const int type = attr.value("type", 0);
                    if ((name == "group" || name == "num_groups") && type == 2) {
                        group = attr.value("i", 0);
                    } else if (name == "eps" && type == 1) {
                        eps = 0.0f;
                        if (attr.contains("f")) {
                            const std::string value_string = attr["f"];
                            if (!StrToFloat(value_string, eps)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid eps value: %s", value_string.c_str());
                                return FAILED;
                            }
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
