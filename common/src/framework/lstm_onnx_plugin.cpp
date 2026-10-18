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
#include "ops_nn_onnx_json.h"

namespace domi {

static Status ParseParamsCommonLSTM(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        int hidden_size = 0;
        bool hidden_size_flag = false;
        const auto attrs = ReadOnnxAttributes(op_src);
        for (const auto& attr : attrs) {
            if (attr.value("name", "") == "hidden_size" && attr.value("type", 0) == OpsNnOnnx::INT) {
                hidden_size_flag = true;
            }
            if (attr.value("name", "") == "direction" && attr.value("type", 0) == OpsNnOnnx::STRING) {
                op_dest.SetAttr("direction", UnescapeOnnxString(attr.value("s", std::string{})));
            }
        }
        if (!hidden_size_flag) {
            OP_LOGD(GetOpName(op_dest).c_str(), "onnx LSTM op has no hidden_size attr.");
            hidden_size = 0;
        }
        op_dest.SetAttr("hidden_size", hidden_size);

        return SUCCESS;
    } catch (const std::exception& e) {
        OP_LOGE(GetOpName(op_dest).c_str(), "ONNX attribute parse error: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Unknown ONNX attribute parse error.");
        return FAILED;
    }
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
