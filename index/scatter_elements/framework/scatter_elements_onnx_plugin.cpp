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
 * \file scatter_elements_plugin.cc
 * \brief
 */

#include "ops_nn_onnx_util.h"

namespace domi {
static Status ParseParamsScatterElements(const ge::Operator& op_src, ge::Operator& op_dest)
try {
    int axis = 0;
    for (const auto& attr : GetOnnxAttributes(op_src)) {
        if (attr.value("name", std::string{}) == "axis") {
            axis = attr.value("i", int64_t{0});
        }
    }
    op_dest.SetAttr("axis", axis);

    std::string reduction = "none";
    for (const auto& attr : GetOnnxAttributes(op_src)) {
        if (attr.value("name", std::string{}) == "reduction" && attr.value("type", 0) == 3) {
            reduction = attr.value("s", std::string{});
            break;
        }
    }
    op_dest.SetAttr("reduction", reduction);

    return SUCCESS;
} catch (const std::exception& e) {
    OP_LOGE(GetOpName(op_dest).c_str(), "ONNX attribute parse error: %s", e.what());
    return FAILED;
} catch (...) {
    OP_LOGE(GetOpName(op_dest).c_str(), "Unknown ONNX attribute parse exception.");
    return FAILED;
}

// register Add op info to GE
REGISTER_CUSTOM_OP("ScatterElements")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::11::ScatterElements"), ge::AscendString("ai.onnx::12::ScatterElements"),
                   ge::AscendString("ai.onnx::13::ScatterElements"), ge::AscendString("ai.onnx::14::ScatterElements"),
                   ge::AscendString("ai.onnx::15::ScatterElements"), ge::AscendString("ai.onnx::16::ScatterElements"),
                   ge::AscendString("ai.onnx::17::ScatterElements"), ge::AscendString("ai.onnx::18::ScatterElements"),
                   ge::AscendString("ai.onnx::9::Scatter"), ge::AscendString("ai.onnx::10::Scatter"),
                   ge::AscendString("ai.onnx::11::Scatter")})
    .ParseParamsByOperatorFn(ParseParamsScatterElements)
    .ImplyType(ImplyType::TVM);
} // namespace domi
