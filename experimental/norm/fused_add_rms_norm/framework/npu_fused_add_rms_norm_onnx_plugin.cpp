/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file npu_fused_add_rms_norm_onnx_plugin.cpp
 * \brief ONNX plugin for FusedAddRmsNorm.
 */
#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"

namespace domi {
using json = nlohmann::json;
static constexpr int ONNX_ATTR_FLOAT = 1;
constexpr float kDefaultEpsilon = 1e-6F;
constexpr float kDefaultScale = 1.0F;

static Status ParseParamsNpuFusedAddRmsNorm(const ge::Operator& op_src, ge::Operator& op_dest)
{
    float epsilon = kDefaultEpsilon;
    float scale = kDefaultScale;
    bool epsilon_found = false;
    bool scale_found = false;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (json& attr : attrs["attribute"]) {
                    std::string attr_name = attr.value("name", "");
                    if (!epsilon_found && attr_name == "epsilon") {
                        epsilon_found = true;
                        if (attr.value("type", 0) == ONNX_ATTR_FLOAT) {
                            if (attr.contains("f")) {
                                std::string epsilon_str = attr["f"];
                                if (!StrToFloat(epsilon_str, epsilon)) {
                                    OP_LOGE(GetOpName(op_dest).c_str(), "invalid epsilon value: %s", epsilon_str.c_str());
                                    return FAILED;
                                }
                            } else {
                                epsilon = 0.0f;
                            }
                        } else {
                            epsilon = kDefaultEpsilon;
                        }
                    } else if (!scale_found && attr_name == "scale") {
                        scale_found = true;
                        if (attr.value("type", 0) == ONNX_ATTR_FLOAT) {
                            if (attr.contains("f")) {
                                std::string scale_str = attr["f"];
                                if (!StrToFloat(scale_str, scale)) {
                                    OP_LOGE(GetOpName(op_dest).c_str(), "invalid scale value: %s", scale_str.c_str());
                                    return FAILED;
                                }
                            } else {
                                scale = 0.0f;
                            }
                        } else {
                            scale = kDefaultScale;
                        }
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
    op_dest.SetAttr("scale", scale);
    return SUCCESS;
}

// register npu_fused_add_rms_norm op info to GE
REGISTER_CUSTOM_OP("FusedAddRmsNorm")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("npu::1::NPUFusedAddRmsNorm"),
        ge::AscendString("ai.onnx::11::NPUFusedAddRmsNorm"),
        ge::AscendString("ai.onnx::12::NPUFusedAddRmsNorm"),
        ge::AscendString("ai.onnx::13::NPUFusedAddRmsNorm"),
        ge::AscendString("ai.onnx::14::NPUFusedAddRmsNorm"),
        ge::AscendString("ai.onnx::15::NPUFusedAddRmsNorm"),
        ge::AscendString("ai.onnx::16::NPUFusedAddRmsNorm"),
        ge::AscendString("ai.onnx::17::NPUFusedAddRmsNorm"),
        ge::AscendString("ai.onnx::18::NPUFusedAddRmsNorm")})
    .ParseParamsByOperatorFn(ParseParamsNpuFusedAddRmsNorm)
    .ImplyType(ImplyType::TVM);
}  // namespace domi
