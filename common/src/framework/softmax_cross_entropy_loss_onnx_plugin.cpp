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
#include "graph/operator.h"
#include "nn_plugin_json.h"
#include "register/register.h"

namespace domi {
static Status ParseParamsSoftmaxCrossEntropyLoss(const ge::Operator& op_src, ge::Operator& op_dest)
{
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
                    if (attr_name == "ignore_index" && attr.value("type", 0) == 2) {
                        int64_t ignore_index = attr.value("i", static_cast<int64_t>(0));
                        op_dest.SetAttr("ignore_index", ignore_index);
                    }
                    if (attr_name == "reduction" && attr.value("type", 0) == 3) {
                        std::string reduction = attr.value("s", std::string(""));
                        op_dest.SetAttr("reduction", reduction);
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
    return SUCCESS;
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
