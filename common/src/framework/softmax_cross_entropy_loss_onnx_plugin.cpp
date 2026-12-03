/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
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
#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"

namespace domi {
using json = nlohmann::json;

// onnx AttributeProto::AttributeType: FLOAT = 1, INT = 2, STRING = 3
static constexpr int64_t ONNX_ATTR_TYPE_INT = 2;
static constexpr int64_t ONNX_ATTR_TYPE_STRING = 3;

static Status ParseParamsSoftmaxCrossEntropyLoss(const ge::Operator& op_src, ge::Operator& op_dest)
{
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            const char* attrs_cstr = attrs_string.GetString();
            if (attrs_cstr == nullptr) {
                return FAILED;
            }
            json attrs = json::parse(attrs_cstr);
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (json& attr : attrs["attribute"]) {
                    if (!attr.is_object()) {
                        continue;
                    }
                    const std::string attr_name = attr.value("name", "");
                    const int64_t attr_type = attr.contains("type") ? attr["type"].get<int64_t>() : 0;
                    // 属性 type 校验：type 与声明不符（含 type 缺省）时按属性缺失处理，
                    // 不写出该属性；属性命中即写出，不做默认值兜底。
                    if (attr_name == "ignore_index" && attr_type == ONNX_ATTR_TYPE_INT) {
                        // GE 序列化 int 属性时会省略值为 0 的 "i" 字段，此时 ignore_index 实际为 0
                        const int64_t ignore_index = attr.contains("i") ? attr["i"].get<int64_t>() : 0;
                        op_dest.SetAttr("ignore_index", ignore_index);
                    }
                    if (attr_name == "reduction" && attr_type == ONNX_ATTR_TYPE_STRING) {
                        // "s" 缺省表示空串，同样不能用默认值兜底
                        const std::string reduction = attr.contains("s") ? attr["s"].get<std::string>() : "";
                        op_dest.SetAttr("reduction", reduction);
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
