/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"

namespace domi {
using json = nlohmann::json;

static const float EPSILON_DEFAULT = 1e-05;

static Status ParseParamsInstanceNormalization(const ge::Operator& op_src, ge::Operator& op_dest)
{
    float epsilon = EPSILON_DEFAULT;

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
                    // 属性 type 与声明不符（非 FLOAT）时按缺失处理，保留默认值
                    if (attr.value("type", 0) != 1) {
                        continue;
                    }
                    const std::string attr_name = attr.value("name", "");
                    if (attr_name == "epsilon") {
                        if (attr.contains("f")) {
                            std::string epsilon_str = attr["f"];
                            if (!StrToFloat(epsilon_str, epsilon)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid epsilon value: %s", epsilon_str.c_str());
                                return FAILED;
                            }
                        } else {
                            // GE 序列化 float 属性时会省略值为 0 的 "f" 字段，
                            // 此时 epsilon 实际值为 0，不能用默认值 1e-05 兜底。
                            epsilon = 0.0f;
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
    op_dest.SetAttr("data_format", "NCHW");

    return SUCCESS;
}
// register Add op info to GE
REGISTER_CUSTOM_OP("InstanceNorm")
    .FrameworkType(ONNX)
    .OriginOpType(
        {ge::AscendString("ai.onnx::8::InstanceNormalization"), ge::AscendString("ai.onnx::9::InstanceNormalization"),
         ge::AscendString("ai.onnx::10::InstanceNormalization"), ge::AscendString("ai.onnx::11::InstanceNormalization"),
         ge::AscendString("ai.onnx::12::InstanceNormalization"), ge::AscendString("ai.onnx::13::InstanceNormalization"),
         ge::AscendString("ai.onnx::14::InstanceNormalization"), ge::AscendString("ai.onnx::15::InstanceNormalization"),
         ge::AscendString("ai.onnx::16::InstanceNormalization"), ge::AscendString("ai.onnx::17::InstanceNormalization"),
         ge::AscendString("ai.onnx::18::InstanceNormalization")})
    .ParseParamsByOperatorFn(ParseParamsInstanceNormalization)
    .ImplyType(ImplyType::TVM);
} // namespace domi
