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
 * \file adaptive_average_pool2d_plugin.cc
 * \brief
 */
#include "graph/operator.h"
#include "nn_plugin_json.h"
#include "register/register.h"

namespace domi {
static const uint32_t ATTR_LOOP_SIZE = 2;

static Status ParseParamsAdaptiveAvgPool2d(const ge::Operator& op_src, ge::Operator& op_dest)
{
    std::vector<int> v_output_size = {};
    bool set_output_size_flag = false;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.is_object() && attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (json& attr : attrs["attribute"]) {
                    if (!attr.is_object()) {
                        continue;
                    }
                    if (attr.value("name", "") == "output_size" && attr.value("type", 0) == 7) {
                        const json& ints_arr = (attr.contains("ints") && attr["ints"].is_array()) ? attr["ints"] :
                                                                                                    json::array();
                        if (ints_arr.size() == ATTR_LOOP_SIZE) {
                            for (const auto& v : ints_arr) {
                                v_output_size.push_back(static_cast<int>(v.get<int64_t>()));
                            }
                        } else {
                            OP_LOGE(GetOpName(op_dest).c_str(), "length of output_size must be 2.");
                        }
                        set_output_size_flag = true;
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
    if (set_output_size_flag) {
        op_dest.SetAttr("output_size", v_output_size);
    } else {
        OP_LOGE(GetOpName(op_dest).c_str(), "onnx AdaptiveAvgPool2d op has no output_size attr.");
    }
    return SUCCESS;
}

// register AdaptiveMaxPool2d op info to GE
REGISTER_CUSTOM_OP("AdaptiveAvgPool2d")
    .FrameworkType(ONNX)
    .OriginOpType(
        {ge::AscendString("ai.onnx::8::AdaptiveAvgPool2d"), ge::AscendString("ai.onnx::9::AdaptiveAvgPool2d"),
         ge::AscendString("ai.onnx::10::AdaptiveAvgPool2d"), ge::AscendString("ai.onnx::11::AdaptiveAvgPool2d"),
         ge::AscendString("ai.onnx::12::AdaptiveAvgPool2d"), ge::AscendString("ai.onnx::13::AdaptiveAvgPool2d"),
         ge::AscendString("ai.onnx::14::AdaptiveAvgPool2d"), ge::AscendString("ai.onnx::15::AdaptiveAvgPool2d"),
         ge::AscendString("ai.onnx::16::AdaptiveAvgPool2d")})
    .ParseParamsByOperatorFn(ParseParamsAdaptiveAvgPool2d)
    .ImplyType(ImplyType::TVM);
} // namespace domi
