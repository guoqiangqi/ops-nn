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
#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"

namespace domi {
using json = nlohmann::json;
static Status ParseParamsBatchNorm(const ge::Operator& op_src, ge::Operator& op_dest)
{
    float epsilon = 0.00001f;
    int64_t training_mode = 0;
    bool has_epsilon = false;
    bool has_training_mode = false;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            const json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (const auto& attr : attrs["attribute"]) {
                    const std::string name = attr.value("name", "");
                    const int type = attr.value("type", 0);
                    if (name == "epsilon" && type == 1 && !has_epsilon) {
                        epsilon = 0.0f;
                        if (attr.contains("f")) {
                            const std::string value_string = attr["f"];
                            if (!StrToFloat(value_string, epsilon)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid epsilon value: %s", value_string.c_str());
                                return FAILED;
                            }
                        }
                        has_epsilon = true;
                    } else if (name == "training_mode" && type == 2 && !has_training_mode) {
                        training_mode = attr.value("i", int64_t{0});
                        has_training_mode = true;
                    }
                }
            }
        } catch (const nlohmann::json::exception& e) {
            OP_LOGE(GetOpName(op_dest).c_str(), "JSON parse error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE(GetOpName(op_dest).c_str(), "get unknown exception, please check compile info json.");
            return FAILED;
        }
    }
    op_dest.SetAttr("epsilon", epsilon);

    const std::string data_format = "NCHW";
    op_dest.SetAttr("data_format", data_format);

    bool is_training = training_mode == 1;
    op_dest.SetAttr("is_training", is_training);
    op_dest.SetAttr("onnx", "onnx");
    return SUCCESS;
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
