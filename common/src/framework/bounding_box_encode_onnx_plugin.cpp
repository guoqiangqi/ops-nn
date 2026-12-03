/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"

namespace domi {
using json = nlohmann::json;

static const int32_t ATTR_TYPE_FLOAT = 1;

static Status ParseParamsBoundingBoxEncode(const ge::Operator& op_src, ge::Operator& op_dest)
{
    std::vector<float> means;
    std::vector<float> stds;
    std::map<std::string, float> attr_map = {{"means0", 0.0f}, {"means1", 0.0f}, {"means2", 0.0f}, {"means3", 0.0f},
                                             {"stds0", 1.0f},  {"stds1", 1.0f},  {"stds2", 1.0f},  {"stds3", 1.0f}};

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
                    if (attr.value("type", 0) != ATTR_TYPE_FLOAT) {
                        continue;
                    }
                    const std::string attr_name = attr.value("name", "");
                    if (attr_map.find(attr_name) == attr_map.end()) {
                        continue;
                    }
                    if (attr.contains("f")) {
                        std::string attr_value_str = attr["f"];
                        float attr_value = 0.0f;
                        if (!StrToFloat(attr_value_str, attr_value)) {
                            OP_LOGE(GetOpName(op_dest).c_str(), "invalid %s value: %s", attr_name.c_str(),
                                    attr_value_str.c_str());
                            return FAILED;
                        }
                        attr_map[attr_name] = attr_value;
                    } else {
                        // GE 序列化 float 属性时会省略值为 0 的 "f" 字段，
                        // 此时属性实际值为 0，不能用默认值兜底。
                        attr_map[attr_name] = 0.0f;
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

    means.push_back(attr_map["means0"]);
    means.push_back(attr_map["means1"]);
    means.push_back(attr_map["means2"]);
    means.push_back(attr_map["means3"]);
    stds.push_back(attr_map["stds0"]);
    stds.push_back(attr_map["stds1"]);
    stds.push_back(attr_map["stds2"]);
    stds.push_back(attr_map["stds3"]);

    op_dest.SetAttr("means", means);
    op_dest.SetAttr("stds", stds);
    return SUCCESS;
}

// register Yolo op info to GE
REGISTER_CUSTOM_OP("BoundingBoxEncode")
    .FrameworkType(ONNX)
    .OriginOpType(
        {ge::AscendString("ai.onnx::11::NPUBoundingBoxEncode"), ge::AscendString("ai.onnx::12::NPUBoundingBoxEncode"),
         ge::AscendString("ai.onnx::13::NPUBoundingBoxEncode"), ge::AscendString("ai.onnx::14::NPUBoundingBoxEncode"),
         ge::AscendString("ai.onnx::15::NPUBoundingBoxEncode"), ge::AscendString("ai.onnx::16::NPUBoundingBoxEncode"),
         ge::AscendString("ai.onnx::17::NPUBoundingBoxEncode"), ge::AscendString("ai.onnx::18::NPUBoundingBoxEncode"),
         ge::AscendString("npu::1::NPUBoundingBoxEncode")})
    .ParseParamsByOperatorFn(ParseParamsBoundingBoxEncode)
    .ImplyType(ImplyType::TVM);
} // namespace domi
