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
const int kTypeInt = 2;

static Status ParseParamsAscendDequant(const ge::Operator& op_src, ge::Operator& op_dest)
{
    int dtype = 0; // DT_FLOAT
    bool sqrt_mode = false;
    bool relu_flag = false;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (const json& attr : attrs["attribute"]) {
                    // 非对象元素（GE 正常序列化不会产生）不匹配任何属性，按"无属性"处理
                    if (!attr.is_object()) {
                        continue;
                    }
                    if (attr.value("name", "") == "dtype" && attr.value("type", 0) == kTypeInt) {
                        dtype = static_cast<int>(attr.value("i", static_cast<int64_t>(0)));
                    } else if (attr.value("name", "") == "sqrt_mode" &&
                               attr.value("i", static_cast<int64_t>(0)) != 0) {
                        sqrt_mode = true;
                    } else if (attr.value("name", "") == "relu_flag" &&
                               attr.value("i", static_cast<int64_t>(0)) != 0) {
                        relu_flag = true;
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

    op_dest.SetAttr("dtype", dtype);
    op_dest.SetAttr("sqrt_mode", sqrt_mode);
    op_dest.SetAttr("relu_flag", relu_flag);

    for (size_t i = 0; i < op_dest.GetInputsSize(); i++) {
        auto tensor = op_dest.GetInputDesc(i);
        tensor.SetOriginFormat(ge::FORMAT_NCHW);
        tensor.SetFormat(ge::FORMAT_NCHW);
        auto ret_x = op_dest.UpdateInputDesc(i, tensor);
        if (ret_x != ge::GRAPH_SUCCESS) {
            OP_LOGE("Dequant", "update input format failed.");
            return FAILED;
        }
    }
    for (size_t i = 0; i < op_dest.GetOutputsSize(); i++) {
        auto tensor = op_dest.GetOutputDesc(i);
        tensor.SetOriginFormat(ge::FORMAT_NCHW);
        tensor.SetFormat(ge::FORMAT_NCHW);
        auto ret_y = op_dest.UpdateOutputDesc(i, tensor);
        if (ret_y != ge::GRAPH_SUCCESS) {
            OP_LOGE("Dequant", "update output format failed.");
            return FAILED;
        }
    }
    return SUCCESS;
}

// register AscendDequant op info to GE
REGISTER_CUSTOM_OP("AscendDequant")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::AscendDequant"), ge::AscendString("ai.onnx::9::AscendDequant"),
                   ge::AscendString("ai.onnx::10::AscendDequant"), ge::AscendString("ai.onnx::11::AscendDequant"),
                   ge::AscendString("ai.onnx::12::AscendDequant"), ge::AscendString("ai.onnx::13::AscendDequant"),
                   ge::AscendString("ai.onnx::14::AscendDequant"), ge::AscendString("ai.onnx::15::AscendDequant"),
                   ge::AscendString("ai.onnx::16::AscendDequant"), ge::AscendString("ai.onnx::17::AscendDequant"),
                   ge::AscendString("ai.onnx::18::AscendDequant"), ge::AscendString("ai.onnx::19::AscendDequant"),
                   ge::AscendString("ai.onnx::20::AscendDequant"), ge::AscendString("ai.onnx::21::AscendDequant"),
                   ge::AscendString("ai.onnx::22::AscendDequant")})
    .ParseParamsByOperatorFn(ParseParamsAscendDequant)
    .ImplyType(ImplyType::TVM);
} // namespace domi
