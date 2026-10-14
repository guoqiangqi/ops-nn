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
 * \file softmax_cross_entropy_loss.cc
 * \brief
 */
#include "nn_onnx_plugin_util.h"

namespace domi {
static Status ParseParamsSoftmaxCrossEntropyLoss(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        const auto& node = op_src;

        for (const auto& attr : GetOnnxAttributes(node)) {
            if (attr.value("name", std::string{}) == "ignore_index" && attr.value("type", 0) == 2) {
                int64_t ignore_index = attr.value("i", int64_t{0});
                op_dest.SetAttr("ignore_index", ignore_index);
            }
            if (attr.value("name", std::string{}) == "reduction" && attr.value("type", 0) == 3) {
                std::string reduction = attr.value("s", std::string{});
                op_dest.SetAttr("reduction", reduction);
            }
        }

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
// register SoftmaxCrossEntropyLoss op info to GE
REGISTER_CUSTOM_OP("SoftmaxCrossEntropyLoss")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::12::SoftmaxCrossEntropyLoss"),
                   ge::AscendString("ai.onnx::13::SoftmaxCrossEntropyLoss"),
                   ge::AscendString("ai.onnx::14::SoftmaxCrossEntropyLoss"),
                   ge::AscendString("ai.onnx::15::SoftmaxCrossEntropyLoss"),
                   ge::AscendString("ai.onnx::16::SoftmaxCrossEntropyLoss"),
                   ge::AscendString("ai.onnx::17::SoftmaxCrossEntropyLoss"),
                   ge::AscendString("ai.onnx::18::SoftmaxCrossEntropyLoss")})
    .ParseParamsByOperatorFn(ParseParamsSoftmaxCrossEntropyLoss)
    .ImplyType(ImplyType::TVM);
} // namespace domi