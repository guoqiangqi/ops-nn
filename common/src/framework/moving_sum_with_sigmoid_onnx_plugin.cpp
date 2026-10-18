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
 * \file moving_sum_with_sigmoid.cc
 * \brief
 */
#include "ops_nn_onnx_json.h"

namespace domi {

static Status ParseParamsMovingSumWithSigmoid(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        const auto attrs = ReadOnnxAttributes(op_src);
        for (const auto& attr : attrs) {
            if (attr.value("name", "") == "ksize") {
                op_dest.SetAttr("ksize", attr.value("i", int64_t{0}));
            }
        }

        return SUCCESS;
    } catch (const std::exception& e) {
        OP_LOGE(GetOpName(op_dest).c_str(), "ONNX attribute parse error: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Unknown ONNX attribute parse error.");
        return FAILED;
    }
}

REGISTER_CUSTOM_OP("MovingSumWithSigmoid")
    .FrameworkType(ONNX)
    .OriginOpType(
        {ge::AscendString("ai.onnx::8::MovingSumWithSigmoid"), ge::AscendString("ai.onnx::9::MovingSumWithSigmoid"),
         ge::AscendString("ai.onnx::10::MovingSumWithSigmoid"), ge::AscendString("ai.onnx::11::MovingSumWithSigmoid"),
         ge::AscendString("ai.onnx::12::MovingSumWithSigmoid"), ge::AscendString("ai.onnx::13::MovingSumWithSigmoid"),
         ge::AscendString("ai.onnx::14::MovingSumWithSigmoid"), ge::AscendString("ai.onnx::15::MovingSumWithSigmoid"),
         ge::AscendString("ai.onnx::16::MovingSumWithSigmoid")})
    .ParseParamsByOperatorFn(ParseParamsMovingSumWithSigmoid)
    .ImplyType(ImplyType::TVM);
} // namespace domi
