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

static const int dtype_int8 = 2;
static const int dtype_int32 = 3;

static Status ParseParamsNpuQuantize(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        const auto attrs = ReadOnnxAttributes(op_src);
        for (const auto& attr : attrs) {
            if (attr.value("name", "") == "axis" && attr.value("type", 0) == OpsNnOnnx::INT) {
                int axis = attr.value("i", int64_t{0});
                op_dest.SetAttr("axis", axis);
            } else if (attr.value("name", "") == "dtype" && attr.value("type", 0) == OpsNnOnnx::INT) {
                int dtype = attr.value("i", int64_t{0});
                if (dtype == dtype_int8) {
                    op_dest.SetAttr("dtype", "torch.qint8");
                } else if (dtype == dtype_int32) {
                    op_dest.SetAttr("dtype", "torch.qint32");
                } else {
                    op_dest.SetAttr("dtype", "torch.quint8");
                }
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
