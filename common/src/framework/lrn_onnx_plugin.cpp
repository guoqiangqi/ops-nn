/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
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
static const uint32_t DIVID_SIZE = 2;

static Status ParseParamsLRN(const ge::Operator& op_src, ge::Operator& op_dst)
{
    float alpha = 0.0001f;
    float beta = 0.75f;
    float bias = 1.0f;
    int32_t size = -1;
    int32_t depth_radius = -1;
    bool bfind_size = false;

    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (json& attr : attrs["attribute"]) {
                    std::string attr_name = attr.value("name", "");
                    if (attr_name == "alpha") {
                        float val = 0.0f;
                        if (attr.contains("f")) {
                            std::string f_str = attr["f"];
                            if (!StrToFloat(f_str, val)) {
                                OP_LOGE(GetOpName(op_dst).c_str(), "invalid alpha value: %s", f_str.c_str());
                                return FAILED;
                            }
                        }
                        alpha = val;
                    } else if (attr_name == "beta") {
                        float val = 0.0f;
                        if (attr.contains("f")) {
                            std::string f_str = attr["f"];
                            if (!StrToFloat(f_str, val)) {
                                OP_LOGE(GetOpName(op_dst).c_str(), "invalid beta value: %s", f_str.c_str());
                                return FAILED;
                            }
                        }
                        beta = val;
                    } else if (attr_name == "bias") {
                        float val = 0.0f;
                        if (attr.contains("f")) {
                            std::string f_str = attr["f"];
                            if (!StrToFloat(f_str, val)) {
                                OP_LOGE(GetOpName(op_dst).c_str(), "invalid bias value: %s", f_str.c_str());
                                return FAILED;
                            }
                        }
                        bias = val;
                    } else if (attr_name == "size") {
                        bfind_size = true;
                        size = static_cast<int32_t>(attr.contains("i") ? attr["i"].get<int64_t>() : 0);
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
