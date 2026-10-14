/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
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
namespace {
const int kTypeFloat = 1;
constexpr float kDefaultEpsilon = 1e-6F;
constexpr float kDefaultScale = 1.0F;

// 迁移前语义逐字保留：只认第一个同名属性——type 不是 FLOAT 即 break 按缺失处理（取默认值），
// 是 FLOAT 则取该属性值（f 键缺省按 proto3 零值 0.0 处理，不落回默认值）。
bool GetOptionalFloatAttr(const json &attrArray, const char *attrName, float defaultValue, float &value)
{
    for (const json &attr : attrArray) {
        if (attr.value("name", "") != attrName) {
            continue;
        }
        if (attr.value("type", 0) == kTypeFloat) {
            if (attr.contains("f")) {
                // float type in json has accuracy loss, so we use string type to store it
                std::string fStr = attr["f"];
                return StrToFloat(fStr, value);
            }
            // GE 序列化 float 属性时会省略值为 0 的 "f" 字段，此时实际值为 0
            value = 0.0F;
            return true;
        }
        break;
    }
    value = defaultValue;
    return true;
}
}  // namespace

static Status ParseParamsNpuFusedAddRmsNorm(const ge::Operator &opSrc, ge::Operator &opDest)
{
    float epsilon = kDefaultEpsilon;
    float scale = kDefaultScale;
    ge::AscendString attrsString;
    if (opSrc.GetAttr("attribute", attrsString) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrsString.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                if (!GetOptionalFloatAttr(attrs["attribute"], "epsilon", kDefaultEpsilon, epsilon)) {
                    OP_LOGE(GetOpName(opDest).c_str(), "invalid epsilon value");
                    return FAILED;
                }
                if (!GetOptionalFloatAttr(attrs["attribute"], "scale", kDefaultScale, scale)) {
                    OP_LOGE(GetOpName(opDest).c_str(), "invalid scale value");
                    return FAILED;
                }
            }
        } catch (const nlohmann::json::exception &e) {
            OP_LOGE(GetOpName(opDest).c_str(), "JSON parse error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE(GetOpName(opDest).c_str(), "get unknown exception, please check compile info json.");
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
}  // namespace domi
