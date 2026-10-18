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

static Status ParseParamsNPUAscendQuantV2(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        const auto attrs = ReadOnnxAttributes(op_src);
        for (const auto& attr : attrs) {
            if (attr.value("name", "") == "axis" && attr.value("type", 0) == OpsNnOnnx::INT) {
                int axis = attr.value("i", int64_t{0});
                op_dest.SetAttr("axis", axis);
            } else if (attr.value("name", "") == "dtype" && attr.value("type", 0) == OpsNnOnnx::INT) {
                int dtype = attr.value("i", int64_t{0});
                op_dest.SetAttr("dtype", dtype);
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

REGISTER_CUSTOM_OP("AscendQuantV2")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("npu::1::NPUAscendQuantV2"), ge::AscendString("ai.onnx::11::NPUAscendQuantV2"),
                   ge::AscendString("ai.onnx::12::NPUAscendQuantV2"), ge::AscendString("ai.onnx::13::NPUAscendQuantV2"),
                   ge::AscendString("ai.onnx::14::NPUAscendQuantV2"), ge::AscendString("ai.onnx::15::NPUAscendQuantV2"),
                   ge::AscendString("ai.onnx::16::NPUAscendQuantV2"), ge::AscendString("ai.onnx::17::NPUAscendQuantV2"),
                   ge::AscendString("ai.onnx::18::NPUAscendQuantV2")})
    .ParseParamsByOperatorFn(ParseParamsNPUAscendQuantV2)
    .ImplyType(ImplyType::TVM);
} // namespace domi
