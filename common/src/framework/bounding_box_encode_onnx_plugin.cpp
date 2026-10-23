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

#include <map>
#include <string>
#include <vector>

namespace domi {
using json = nlohmann::json;

static Status ParseParamsBoundingBoxEncode(const ge::Operator& op_src, ge::Operator& op_dest)
{
    std::vector<float> means;
    std::vector<float> stds;
    std::map<std::string, float> attr_map = {{"means0", 0.0f}, {"means1", 0.0f}, {"means2", 0.0f}, {"means3", 0.0f},
                                             {"stds0", 1.0f},  {"stds1", 1.0f},  {"stds2", 1.0f},  {"stds3", 1.0f}};
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (const auto& attr : attrs["attribute"]) {
                    if (attr.value("type", 0) != 1) {
                        continue;
                    }
                    const std::string name = attr.value("name", "");
                    if (attr_map.find(name) == attr_map.end()) {
                        continue;
                    }
                    float value = 0.0f;
                    if (attr.contains("f")) {
                        const std::string value_string = attr["f"];
                        if (!StrToFloat(value_string, value)) {
                            OP_LOGE(GetOpName(op_dest).c_str(), "invalid %s value: %s", name.c_str(),
                                    value_string.c_str());
                            return FAILED;
                        }
                    }
                    attr_map[name] = value;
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
