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
 * \file npu_add_rms_norm_plugin.cc
 * \brief
 */
#include "nn_onnx_plugin_util.h"

namespace domi {
static Status ParseParamsNpuAddRmsNorm(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        const auto& node = op_src;
        float epsilon = 1e-6;
        op_dest.SetAttr("epsilon", epsilon);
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

// register npu_rms_norm op info to GE
REGISTER_CUSTOM_OP("AddRmsNorm")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("npu::1::NPUAddRmsNorm"), ge::AscendString("ai.onnx::11::NPUAddRmsNorm"),
                   ge::AscendString("ai.onnx::12::NPUAddRmsNorm"), ge::AscendString("ai.onnx::13::NPUAddRmsNorm"),
                   ge::AscendString("ai.onnx::14::NPUAddRmsNorm"), ge::AscendString("ai.onnx::15::NPUAddRmsNorm"),
                   ge::AscendString("ai.onnx::16::NPUAddRmsNorm"), ge::AscendString("ai.onnx::17::NPUAddRmsNorm"),
                   ge::AscendString("ai.onnx::18::NPUAddRmsNorm")})
    .ParseParamsByOperatorFn(ParseParamsNpuAddRmsNorm)
    .ImplyType(ImplyType::TVM);
} // namespace domi
