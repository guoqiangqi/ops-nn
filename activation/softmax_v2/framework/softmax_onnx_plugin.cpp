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

static Status ParseParamsSoftmax(const ge::Operator& op_src, ge::Operator& op_dest, std::vector<int>& v_axis)
{
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) != ge::GRAPH_SUCCESS) {
        return SUCCESS;
    }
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
                // 属性 type 与声明不符（非 INT）时按缺失处理，不参与解析
                if (attr.value("type", 0) != 2) {
                    continue;
                }
                const std::string attr_name = attr.value("name", "");
                if (attr_name != "axis") {
                    continue;
                }
                if (attr.contains("i")) {
                    v_axis.push_back(static_cast<int>(attr["i"].get<int64_t>()));
                } else {
                    // GE 序列化 int 属性时会省略值为 0 的 "i" 字段，此时 axis 实际为 0，
                    // 不能用默认值兜底。
                    v_axis.push_back(0);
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

    return SUCCESS;
}

static Status ParseParamsSoftmaxV11(const ge::Operator& op_src, ge::Operator& op_dest)
{
    std::vector<int> v_axis;
    auto ret = ParseParamsSoftmax(op_src, op_dest, v_axis);
    if (ret != SUCCESS) {
        OP_LOGE(GetOpName(op_dest).c_str(), "acquire attr from attribute json failed.");
        return FAILED;
    }
    if (v_axis.empty()) {
        v_axis.push_back(1);
    }
    op_dest.SetAttr("axes", v_axis);
    op_dest.SetAttr("need_fusion", 1);
    return SUCCESS;
}

static Status ParseParamsSoftmaxV13(const ge::Operator& op_src, ge::Operator& op_dest)
{
    std::vector<int> v_axis;
    auto ret = ParseParamsSoftmax(op_src, op_dest, v_axis);
    if (ret != SUCCESS) {
        OP_LOGE(GetOpName(op_dest).c_str(), "acquire attr from attribute json failed.");
        return FAILED;
    }
    if (v_axis.empty()) {
        // default value in version 13.
        v_axis.push_back(-1);
    }
    op_dest.SetAttr("axes", v_axis);
    return SUCCESS;
}

REGISTER_CUSTOM_OP("SoftmaxV2")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::Softmax"), ge::AscendString("ai.onnx::9::Softmax"),
                   ge::AscendString("ai.onnx::10::Softmax"), ge::AscendString("ai.onnx::11::Softmax"),
                   ge::AscendString("ai.onnx::12::Softmax")})
    .ParseParamsByOperatorFn(ParseParamsSoftmaxV11)
    .ImplyType(ImplyType::TVM);

REGISTER_CUSTOM_OP("SoftmaxV2")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::13::Softmax"), ge::AscendString("ai.onnx::14::Softmax"),
                   ge::AscendString("ai.onnx::15::Softmax"), ge::AscendString("ai.onnx::16::Softmax"),
                   ge::AscendString("ai.onnx::17::Softmax"), ge::AscendString("ai.onnx::18::Softmax")})
    .ParseParamsByOperatorFn(ParseParamsSoftmaxV13)
    .ImplyType(ImplyType::TVM);
} // namespace domi
