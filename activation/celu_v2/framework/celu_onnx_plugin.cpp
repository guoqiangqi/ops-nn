/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "nn_onnx_plugin_util.h"

namespace domi {
static Status ParseParamsCelu(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        const auto& node = op_src;
        float alpha_value = 1.0;
        op_dest.SetAttr("alpha", alpha_value);
        for (const auto& attr : GetOnnxAttributes(node)) {
            if (!attr.is_object()) {
                continue;
            }
            if (attr.value("name", std::string{}) == "alpha" && attr.value("type", 0) == 1) {
                alpha_value = GetOnnxFloat(attr);
                op_dest.SetAttr("alpha1", alpha_value);
                op_dest.SetAttr("alpha2", alpha_value);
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
// register Celu op info to GE
REGISTER_CUSTOM_OP("Celu")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::Celu"), ge::AscendString("ai.onnx::9::Celu"),
                   ge::AscendString("ai.onnx::10::Celu"), ge::AscendString("ai.onnx::11::Celu"),
                   ge::AscendString("ai.onnx::12::Celu"), ge::AscendString("ai.onnx::13::Celu"),
                   ge::AscendString("ai.onnx::14::Celu"), ge::AscendString("ai.onnx::15::Celu"),
                   ge::AscendString("ai.onnx::16::Celu"), ge::AscendString("ai.onnx::17::Celu"),
                   ge::AscendString("ai.onnx::18::Celu")})
    .ParseParamsByOperatorFn(ParseParamsCelu)
    .ImplyType(ImplyType::TVM);
} // namespace domi
