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
 * \file batch_normalization_plugin.cpp
 * \brief
 */
#include "ops_nn_onnx_json.h"

namespace domi {

static Status ParseParamsBatchNorm(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        float epsilon = 0.00001;
        const auto attrs = ReadOnnxAttributes(op_src);
        for (const auto& attr : attrs) {
            if (attr.value("name", "") == "epsilon" && attr.value("type", 0) == OpsNnOnnx::FLOAT) {
                epsilon = ReadOnnxFloat(attr);
                break;
            }
        }
        op_dest.SetAttr("epsilon", epsilon);

        const std::string data_format = "NCHW";
        op_dest.SetAttr("data_format", data_format);

        int64_t training_mode = 0;
        for (const auto& attr : attrs) {
            if (attr.value("name", "") == "training_mode" && attr.value("type", 0) == OpsNnOnnx::INT) {
                training_mode = attr.value("i", int64_t{0});
                break;
            }
        }
        bool is_training = training_mode == 1;
        op_dest.SetAttr("is_training", is_training);
        op_dest.SetAttr("onnx", "onnx");
        return SUCCESS;
    } catch (const std::exception& e) {
        OP_LOGE(GetOpName(op_dest).c_str(), "ONNX attribute parse error: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Unknown ONNX attribute parse error.");
        return FAILED;
    }
}

// register ReduceMean op info to GE
REGISTER_CUSTOM_OP("BatchNorm")
    .FrameworkType(ONNX)
    .OriginOpType(
        {ge::AscendString("ai.onnx::8::BatchNormalization"), ge::AscendString("ai.onnx::9::BatchNormalization"),
         ge::AscendString("ai.onnx::10::BatchNormalization"), ge::AscendString("ai.onnx::11::BatchNormalization"),
         ge::AscendString("ai.onnx::12::BatchNormalization"), ge::AscendString("ai.onnx::13::BatchNormalization"),
         ge::AscendString("ai.onnx::14::BatchNormalization"), ge::AscendString("ai.onnx::15::BatchNormalization"),
         ge::AscendString("ai.onnx::16::BatchNormalization"), ge::AscendString("ai.onnx::17::BatchNormalization"),
         ge::AscendString("ai.onnx::18::BatchNormalization")})
    .ParseParamsByOperatorFn(ParseParamsBatchNorm)
    .ImplyType(ImplyType::TVM);
} // namespace domi
