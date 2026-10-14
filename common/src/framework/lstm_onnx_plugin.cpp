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
#include "nn_onnx_plugin_util.h"

namespace domi {

static Status ParseParamsCommonLSTM(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        const auto& node = op_src;

        int hidden_size = 0;
        bool hidden_size_flag = false;
        for (const auto& attr : GetOnnxAttributes(node)) {
            if (attr.value("name", std::string{}) == "hidden_size" && attr.value("type", 0) == 2) {
                hidden_size_flag = true;
            }
            if (attr.value("name", std::string{}) == "direction" && attr.value("type", 0) == 3) {
                op_dest.SetAttr("direction", attr.value("s", std::string{}));
            }
        }
        if (!hidden_size_flag) {
            OP_LOGD(GetOpName(op_dest).c_str(), "onnx LSTM op has no hidden_size attr.");
            hidden_size = 0;
        }
        op_dest.SetAttr("hidden_size", hidden_size);

        return SUCCESS;

    } catch (const nlohmann::json::exception& error) {
        OP_LOGE(GetOpName(op_src).c_str(), "ONNX JSON parse error: %s", error.what());
        return FAILED;
    } catch (const std::exception& error) {
        OP_LOGE(GetOpName(op_src).c_str(), "ONNX attribute error: %s", error.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_src).c_str(), "Unexpected ONNX attribute parsing error.");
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