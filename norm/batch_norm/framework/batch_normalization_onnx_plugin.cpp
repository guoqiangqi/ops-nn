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

static const float EPSILON_DEFAULT = 0.00001f;
static const int32_t ATTR_TYPE_FLOAT = 1;
static const int32_t ATTR_TYPE_INT = 2;

static Status ParseParamsBatchNorm(const ge::Operator& op_src, ge::Operator& op_dest)
{
    float epsilon = EPSILON_DEFAULT;
    int64_t training_mode = 0;

    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            const char* attrs_cstr = attrs_string.GetString();
            if (attrs_cstr == nullptr) {
                return FAILED;
            }
            json attrs = json::parse(attrs_cstr);
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (json& attr : attrs["attribute"]) {
                    if (!attr.is_object()) {
                        continue;
                    }
                    if (attr.value("name", "") != "epsilon") {
                        continue;
                    }
                    int32_t attr_type = attr.contains("type") ? attr["type"].get<int32_t>() : 0;
                    if (attr_type != ATTR_TYPE_FLOAT) {
                        continue;
                    }
                    if (attr.contains("f")) {
                        std::string epsilon_str = attr["f"];
                        if (!StrToFloat(epsilon_str, epsilon)) {
                            OP_LOGE(GetOpName(op_dest).c_str(), "invalid epsilon value: %s", epsilon_str.c_str());
                            return FAILED;
                        }
                    } else {
                        // GE 序列化 float 属性时会省略值为 0 的 "f" 字段，
                        // 此时 epsilon 实际值为 0，不能用默认值 0.00001 兜底。
                        epsilon = 0.0f;
                    }
                    break;
                }
                for (json& attr : attrs["attribute"]) {
                    if (!attr.is_object()) {
                        continue;
                    }
                    if (attr.value("name", "") != "training_mode") {
                        continue;
                    }
                    int32_t attr_type = attr.contains("type") ? attr["type"].get<int32_t>() : 0;
                    if (attr_type != ATTR_TYPE_INT) {
                        continue;
                    }
                    training_mode = attr.contains("i") ? attr["i"].get<int64_t>() : 0;
                    break;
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
