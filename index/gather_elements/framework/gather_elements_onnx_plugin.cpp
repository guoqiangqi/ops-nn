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
 * \file gather_plugin.cpp
 * \brief
 */
#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"

namespace domi {
using json = nlohmann::json;

static constexpr int ONNX_ATTR_INT = 2;

static Status ParseParamsGatherElements(const ge::Operator& op_src, ge::Operator& op_dest)
{
    int dim_value = 0;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (json& attr : attrs["attribute"]) {
                    // 迁移前 for 循环无 break：同名 axis 后者覆盖前者
                    if (attr.value("name", "") == "axis" && attr.value("type", 0) == ONNX_ATTR_INT) {
                        dim_value = static_cast<int>(attr.contains("i") ? attr["i"].get<int64_t>() : 0);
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
    op_dest.SetAttr("dim", dim_value);
    return SUCCESS;
}

REGISTER_CUSTOM_OP("GatherElements")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::GatherElements"), ge::AscendString("ai.onnx::9::GatherElements"),
                   ge::AscendString("ai.onnx::10::GatherElements"), ge::AscendString("ai.onnx::11::GatherElements"),
                   ge::AscendString("ai.onnx::12::GatherElements"), ge::AscendString("ai.onnx::13::GatherElements"),
                   ge::AscendString("ai.onnx::14::GatherElements"), ge::AscendString("ai.onnx::15::GatherElements"),
                   ge::AscendString("ai.onnx::16::GatherElements"), ge::AscendString("ai.onnx::17::GatherElements"),
                   ge::AscendString("ai.onnx::18::GatherElements")})
    .ParseParamsByOperatorFn(ParseParamsGatherElements)
    .ImplyType(ImplyType::TVM);
} // namespace domi
