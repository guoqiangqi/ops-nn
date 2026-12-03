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

static constexpr int64_t ONNX_ATTR_TYPE_INT = 2;

static Status ParseParamsAscendDequant(const ge::Operator& op_src, ge::Operator& op_dest)
{
    int dtype = 0; // DT_FLOAT
    bool sqrt_mode = false;
    bool relu_flag = false;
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
                    // 单层 if/else if 链且无 break：同名属性重复出现时最后一个生效
                    if (attr_name == "dtype" && attr.value("type", 0) == ONNX_ATTR_TYPE_INT) {
                        // GE 序列化 int 属性时会省略值为 0 的 "i" 字段，此时 dtype 实际值为 0
                        dtype = attr.contains("i") ? attr["i"].get<int64_t>() : 0;
                    } else if (attr_name == "sqrt_mode" && attr.contains("i") && attr["i"].get<int64_t>() != 0) {
                        // sqrt_mode / relu_flag 不做 type 校验，属性名命中且 i != 0 即置 true，且从不复位
                        sqrt_mode = true;
                    } else if (attr_name == "relu_flag" && attr.contains("i") && attr["i"].get<int64_t>() != 0) {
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
