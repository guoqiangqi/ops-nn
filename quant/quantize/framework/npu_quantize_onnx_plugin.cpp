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
static const int dtype_int8 = 2;
static const int dtype_int32 = 3;

static Status ParseParamsNpuQuantize(const ge::Operator& opSrc, ge::Operator& opDest)
{
    try {
        static_cast<void>(GetOnnxAttributes(opSrc));
        const auto& node = opSrc;

        for (const auto& attr : GetOnnxAttributes(node)) {
            if (attr.value("name", std::string{}) == "axis" && attr.value("type", 0) == 2) {
                int axis = attr.value("i", int64_t{0});
                opDest.SetAttr("axis", axis);
            } else if (attr.value("name", std::string{}) == "dtype" && attr.value("type", 0) == 2) {
                int dtype = attr.value("i", int64_t{0});
                if (dtype == dtype_int8) {
                    opDest.SetAttr("dtype", "torch.qint8");
                } else if (dtype == dtype_int32) {
                    opDest.SetAttr("dtype", "torch.qint32");
                } else {
                    opDest.SetAttr("dtype", "torch.quint8");
                }
            }
        }

        return SUCCESS;

    } catch (const nlohmann::json::exception& error) {
        OP_LOGE(GetOpName(opSrc).c_str(), "ONNX JSON parse error: %s", error.what());
        return FAILED;
    } catch (const std::exception& error) {
        OP_LOGE(GetOpName(opSrc).c_str(), "ONNX attribute error: %s", error.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(opSrc).c_str(), "Unexpected ONNX attribute parsing error.");
        return FAILED;
    }
}

REGISTER_CUSTOM_OP("Quantize")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("npu::1::NPUQuantize"), ge::AscendString("ai.onnx::11::NPUQuantize"),
                   ge::AscendString("ai.onnx::12::NPUQuantize"), ge::AscendString("ai.onnx::13::NPUQuantize"),
                   ge::AscendString("ai.onnx::14::NPUQuantize"), ge::AscendString("ai.onnx::15::NPUQuantize"),
                   ge::AscendString("ai.onnx::16::NPUQuantize"), ge::AscendString("ai.onnx::17::NPUQuantize"),
                   ge::AscendString("ai.onnx::18::NPUQuantize")})
    .ParseParamsByOperatorFn(ParseParamsNpuQuantize)
    .ImplyType(ImplyType::TVM);
} // namespace domi
