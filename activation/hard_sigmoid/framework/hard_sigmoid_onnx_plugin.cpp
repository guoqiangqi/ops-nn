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
 * \file hard_sigmoid_plugin.cc
 * \brief
 */

#include "ops_nn_onnx_json.h"

namespace domi {

static Status parse_params_hard_sigmoid(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        float alpha = 0.2;
        float beta = 0.5;
        const auto attrs = ReadOnnxAttributes(op_src);
        for (const auto& attr : attrs) {
            if (attr.value("name", "") == "alpha" && attr.value("type", 0) == OpsNnOnnx::FLOAT) {
                alpha = static_cast<float>(ReadOnnxFloat(attr));
            } else if (attr.value("name", "") == "beta" && attr.value("type", 0) == OpsNnOnnx::FLOAT) {
                beta = static_cast<float>(ReadOnnxFloat(attr));
            }
        }
        op_dest.SetAttr("alpha", alpha);
        op_dest.SetAttr("beta", beta);
        return SUCCESS;
    } catch (const std::exception& e) {
        OP_LOGE(GetOpName(op_dest).c_str(), "ONNX attribute parse error: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Unknown ONNX attribute parse error.");
        return FAILED;
    }
}

// register HardSigmoid op info to GE
REGISTER_CUSTOM_OP("HardSigmoid")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::1::HardSigmoid"), ge::AscendString("ai.onnx::6::HardSigmoid"),
                   ge::AscendString("ai.onnx::8::HardSigmoid"), ge::AscendString("ai.onnx::9::HardSigmoid"),
                   ge::AscendString("ai.onnx::10::HardSigmoid"), ge::AscendString("ai.onnx::11::HardSigmoid"),
                   ge::AscendString("ai.onnx::12::HardSigmoid"), ge::AscendString("ai.onnx::13::HardSigmoid"),
                   ge::AscendString("ai.onnx::14::HardSigmoid"), ge::AscendString("ai.onnx::15::HardSigmoid"),
                   ge::AscendString("ai.onnx::16::HardSigmoid"), ge::AscendString("ai.onnx::17::HardSigmoid"),
                   ge::AscendString("ai.onnx::18::HardSigmoid")})
    .ParseParamsByOperatorFn(parse_params_hard_sigmoid)
    .ImplyType(ImplyType::TVM);
} // namespace domi
