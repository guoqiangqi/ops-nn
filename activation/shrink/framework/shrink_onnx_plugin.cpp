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

static const float BIAS_DEFAULT = 0.0;
static const float LAMBD_DEFAULT = 0.5;
static const int32_t ATTR_TYPE_FLOAT = 1;

static Status ParseParamsShrink(const ge::Operator& op_src, ge::Operator& op_dest)
{
    float bias = BIAS_DEFAULT;
    float lambd = LAMBD_DEFAULT;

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
                    std::string attr_name = attr.value("name", "");
                    int32_t attr_type = attr.contains("type") ? attr["type"].get<int32_t>() : 0;
                    if (attr_name == "bias" && attr_type == ATTR_TYPE_FLOAT) {
                        if (attr.contains("f")) {
                            std::string bias_str = attr["f"];
                            if (!StrToFloat(bias_str, bias)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid bias value: %s", bias_str.c_str());
                                return FAILED;
                            }
                        } else {
                            // GE 序列化 float 属性时会省略值为 0 的 "f" 字段，
                            // 此时 bias 实际值为 0，不能用默认值兜底。
                            bias = 0.0f;
                        }
                    }
                    if (attr_name == "lambd" && attr_type == ATTR_TYPE_FLOAT) {
                        if (attr.contains("f")) {
                            std::string lambd_str = attr["f"];
                            if (!StrToFloat(lambd_str, lambd)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid lambd value: %s", lambd_str.c_str());
                                return FAILED;
                            }
                        } else {
                            // GE 序列化 float 属性时会省略值为 0 的 "f" 字段，
                            // 此时 lambd 实际值为 0，不能用默认值 0.5 兜底。
                            lambd = 0.0f;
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

    op_dest.SetAttr("bias", bias);
    op_dest.SetAttr("lambd", lambd);

    return SUCCESS;
}

// register Shrink op info to GE
REGISTER_CUSTOM_OP("Shrink")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::9::Shrink"), ge::AscendString("ai.onnx::10::Shrink"),
                   ge::AscendString("ai.onnx::11::Shrink"), ge::AscendString("ai.onnx::12::Shrink"),
                   ge::AscendString("ai.onnx::13::Shrink"), ge::AscendString("ai.onnx::14::Shrink"),
                   ge::AscendString("ai.onnx::15::Shrink"), ge::AscendString("ai.onnx::16::Shrink"),
                   ge::AscendString("ai.onnx::17::Shrink"), ge::AscendString("ai.onnx::18::Shrink")})
    .ParseParamsByOperatorFn(ParseParamsShrink)
    .ImplyType(ImplyType::TVM);
} // namespace domi
