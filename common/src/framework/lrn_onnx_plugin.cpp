/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"

namespace domi {
using json = nlohmann::json;
static const uint32_t DIVID_SIZE = 2;

static Status ParseParamsLRN(const ge::Operator& op_src, ge::Operator& op_dst)
{
    float alpha = 0.0001;
    float beta = 0.75;
    float bias = 1.0;
    int32_t size = -1;
    int32_t depth_radius = -1;
    bool bfind_size = false;

    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (const json& attr : attrs["attribute"]) {
                    const std::string attr_name = attr.value("name", "");
                    if (attr_name == "alpha") {
                        if (attr.contains("f")) {
                            // float type in json has accuracy loss, so we use string type to store it
                            std::string alpha_str = attr["f"];
                            if (!StrToFloat(alpha_str, alpha)) {
                                OP_LOGE(GetOpName(op_dst).c_str(), "invalid alpha value: %s", alpha_str.c_str());
                                return FAILED;
                            }
                        } else {
                            // GE 序列化 float 属性时会省略值为 0 的 "f" 字段，此时 alpha 实际值为 0
                            alpha = 0.0f;
                        }
                    } else if (attr_name == "beta") {
                        if (attr.contains("f")) {
                            // float type in json has accuracy loss, so we use string type to store it
                            std::string beta_str = attr["f"];
                            if (!StrToFloat(beta_str, beta)) {
                                OP_LOGE(GetOpName(op_dst).c_str(), "invalid beta value: %s", beta_str.c_str());
                                return FAILED;
                            }
                        } else {
                            // "f" 字段缺省时 beta 实际值为 0
                            beta = 0.0f;
                        }
                    } else if (attr_name == "bias") {
                        if (attr.contains("f")) {
                            // float type in json has accuracy loss, so we use string type to store it
                            std::string bias_str = attr["f"];
                            if (!StrToFloat(bias_str, bias)) {
                                OP_LOGE(GetOpName(op_dst).c_str(), "invalid bias value: %s", bias_str.c_str());
                                return FAILED;
                            }
                        } else {
                            // "f" 字段缺省时 bias 实际值为 0
                            bias = 0.0f;
                        }
                    } else if (attr_name == "size") {
                        bfind_size = true;
                        size = attr.value("i", static_cast<int64_t>(0));
                    }
                }
            }
        } catch (const nlohmann::json::exception& e) {
            OP_LOGE(GetOpName(op_dst).c_str(), "JSON parse error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE(GetOpName(op_dst).c_str(), "get unknown exception, please check compile info json.");
            return FAILED;
        }
    }

    if (!bfind_size) {
        OP_LOGE(GetOpName(op_dst).c_str(), "Message do not have attr size");
        return FAILED;
    }

    if (size == 0) {
        OP_LOGE(GetOpName(op_dst).c_str(), "Attr size must be odd num");
        return FAILED;
    }
    alpha = alpha / size;
    depth_radius = (size - 1) / DIVID_SIZE;
    op_dst.SetAttr("depth_radius", depth_radius);
    op_dst.SetAttr("bias", bias);
    op_dst.SetAttr("alpha", alpha);
    op_dst.SetAttr("beta", beta);
    op_dst.SetAttr("norm_region", "ACROSS_CHANNELS");
    return SUCCESS;
}

REGISTER_CUSTOM_OP("LRN")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::LRN"), ge::AscendString("ai.onnx::9::LRN"),
                   ge::AscendString("ai.onnx::10::LRN"), ge::AscendString("ai.onnx::11::LRN"),
                   ge::AscendString("ai.onnx::12::LRN"), ge::AscendString("ai.onnx::13::LRN"),
                   ge::AscendString("ai.onnx::14::LRN"), ge::AscendString("ai.onnx::15::LRN"),
                   ge::AscendString("ai.onnx::16::LRN"), ge::AscendString("ai.onnx::17::LRN"),
                   ge::AscendString("ai.onnx::18::LRN")})
    .ParseParamsByOperatorFn(ParseParamsLRN)
    .ImplyType(ImplyType::TVM);
} //  namespace domi
