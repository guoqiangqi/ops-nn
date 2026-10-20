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
 * \file common_lstm_plugin.cpp
 * \brief
 */
#include "graph/operator.h"
#include "nn_plugin_json.h"
#include "register/register.h"

namespace domi {

static Status ParseParamsCommonLSTM(const ge::Operator& op_src, ge::Operator& op_dest)
{
    int hidden_size = 0;
    bool hidden_size_flag = false;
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
                    if (attr_name == "hidden_size" && attr.value("type", 0) == 2) {
                        hidden_size_flag = true;
                    }
                    if (attr_name == "direction" && attr.value("type", 0) == 3) {
                        op_dest.SetAttr("direction", attr.value("s", std::string("")));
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
    if (!hidden_size_flag) {
        OP_LOGD(GetOpName(op_dest).c_str(), "onnx LSTM op has no hidden_size attr.");
        hidden_size = 0;
    }
    op_dest.SetAttr("hidden_size", hidden_size);
    return SUCCESS;
}

REGISTER_CUSTOM_OP("CommonLSTM")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::LSTM"), ge::AscendString("ai.onnx::9::LSTM"),
                   ge::AscendString("ai.onnx::10::LSTM"), ge::AscendString("ai.onnx::11::LSTM"),
                   ge::AscendString("ai.onnx::12::LSTM"), ge::AscendString("ai.onnx::13::LSTM"),
                   ge::AscendString("ai.onnx::14::LSTM"), ge::AscendString("ai.onnx::15::LSTM"),
                   ge::AscendString("ai.onnx::16::LSTM"), ge::AscendString("ai.onnx::17::LSTM"),
                   ge::AscendString("ai.onnx::18::LSTM")})
    .ParseParamsByOperatorFn(ParseParamsCommonLSTM)
    .ImplyType(ImplyType::TVM);
} // namespace domi
