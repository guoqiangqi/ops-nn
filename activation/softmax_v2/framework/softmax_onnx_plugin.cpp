/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ops_nn_onnx_json.h"

namespace domi {
static Status ParseParamsSoftmax(const nlohmann::json& attrs, std::vector<int>& v_axis)
{
    for (const auto& attr : attrs) {
        if (attr.value("name", "") == "axis" && attr.value("type", 0) == OpsNnOnnx::INT) {
            v_axis.push_back(attr.value("i", int64_t{0}));
        }
    }

    return SUCCESS;
}

static Status ParseParamsSoftmaxV11(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        std::vector<int> v_axis;
        const auto attrs = ReadOnnxAttributes(op_src);
        auto ret = ParseParamsSoftmax(attrs, v_axis);
        if (ret != SUCCESS) {
            OP_LOGE(GetOpName(op_dest).c_str(), "Acquire ONNX attributes failed.");
            return FAILED;
        }
        if (v_axis.empty()) {
            v_axis.push_back(1);
        }
        op_dest.SetAttr("axes", v_axis);
        op_dest.SetAttr("need_fusion", 1);
        return SUCCESS;
    } catch (const std::exception& e) {
        OP_LOGE(GetOpName(op_dest).c_str(), "ONNX attribute parse error: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Unknown ONNX attribute parse error.");
        return FAILED;
    }
}

static Status ParseParamsSoftmaxV13(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        const auto attrs = ReadOnnxAttributes(op_src);
        std::vector<int> v_axis;
        auto ret = ParseParamsSoftmax(attrs, v_axis);
        if (ret != SUCCESS) {
            OP_LOGE(GetOpName(op_dest).c_str(), "Acquire ONNX attributes failed.");
            return FAILED;
        }
        if (v_axis.empty()) {
            // default value in version 13.
            v_axis.push_back(-1);
        }
        op_dest.SetAttr("axes", v_axis);
        return SUCCESS;
    } catch (const std::exception& e) {
        OP_LOGE(GetOpName(op_dest).c_str(), "ONNX attribute parse error: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Unknown ONNX attribute parse error.");
        return FAILED;
    }
}

REGISTER_CUSTOM_OP("SoftmaxV2")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::Softmax"), ge::AscendString("ai.onnx::9::Softmax"),
                   ge::AscendString("ai.onnx::10::Softmax"), ge::AscendString("ai.onnx::11::Softmax"),
                   ge::AscendString("ai.onnx::12::Softmax")})
    .ParseParamsByOperatorFn(ParseParamsSoftmaxV11)
    .ImplyType(ImplyType::TVM);

REGISTER_CUSTOM_OP("SoftmaxV2")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::13::Softmax"), ge::AscendString("ai.onnx::14::Softmax"),
                   ge::AscendString("ai.onnx::15::Softmax"), ge::AscendString("ai.onnx::16::Softmax"),
                   ge::AscendString("ai.onnx::17::Softmax"), ge::AscendString("ai.onnx::18::Softmax")})
    .ParseParamsByOperatorFn(ParseParamsSoftmaxV13)
    .ImplyType(ImplyType::TVM);
} // namespace domi
