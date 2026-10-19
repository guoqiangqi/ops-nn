/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file npu_fused_add_rms_norm_onnx_plugin.cpp
 * \brief ONNX plugin for FusedAddRmsNorm.
 */
#include "graph/operator.h"
#include "nn_plugin_json.h"
#include "register/register.h"

namespace domi {
namespace {
constexpr float kDefaultEpsilon = 1e-6F;
constexpr float kDefaultScale = 1.0F;

// 返回 false 表示取值非法；未命中或类型不符时保持 defaultValue（found 置 false）
bool GetOptionalFloatAttr(const json& attrs, const char *attrName, float defaultValue, float& out)
{
    for (const auto &attr : attrs) {
        if (!attr.is_object()) {
            continue;
        }
        if (attr.value("name", "") != attrName) {
            continue;
        }
        if (attr.value("type", 0) == 1) {
            if (attr.contains("f")) {
                return JsonValToFloat(attr["f"], out);
            }
            // GE 序列化 float 属性时会省略值为 0 的 "f" 字段，此时实际值为 0
            out = 0.0F;
            return true;
        }
        break;
    }
    out = defaultValue;
    return true;
}
}  // namespace

static Status ParseParamsNpuFusedAddRmsNorm(const ge::Operator &opSrc, ge::Operator &opDest)
{
    float epsilon = kDefaultEpsilon;
    float scale = kDefaultScale;
    ge::AscendString attrs_string;
    if (opSrc.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.is_object() && attrs.contains("attribute") && attrs["attribute"].is_array()) {
                float value = kDefaultEpsilon;
                if (!GetOptionalFloatAttr(attrs["attribute"], "epsilon", kDefaultEpsilon, value)) {
                    OP_LOGE(GetOpName(opDest).c_str(), "invalid epsilon value");
                    return FAILED;
                }
                epsilon = value;
                if (!GetOptionalFloatAttr(attrs["attribute"], "scale", kDefaultScale, value)) {
                    OP_LOGE(GetOpName(opDest).c_str(), "invalid scale value");
                    return FAILED;
                }
                scale = value;
            }
        } catch (const nlohmann::json::exception& e) {
            OP_LOGE(GetOpName(opDest).c_str(), "JSON parse error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE(GetOpName(opDest).c_str(), "get unknown exception, please check attribute json.");
            return FAILED;
        }
    }

    opDest.SetAttr("epsilon", epsilon);
    opDest.SetAttr("scale", scale);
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
} // namespace domi
