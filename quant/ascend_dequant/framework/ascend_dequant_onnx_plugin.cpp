/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "nn_onnx_plugin_util.h"

namespace domi {

static Status ParseParamsAscendDequant(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        const auto& node = op_src;

        int dtype = 0; // DT_FLOAT
        bool sqrt_mode = false;
        bool relu_flag = false;
        for (const auto& attr : GetOnnxAttributes(node)) {
            if (!attr.is_object()) {
                continue;
            }
            if (attr.value("name", std::string{}) == "dtype" && attr.value("type", 0) == 2) {
                dtype = attr.value("i", int64_t{0});
            } else if (attr.value("name", std::string{}) == "sqrt_mode" && attr.value("i", int64_t{0}) != 0) {
                sqrt_mode = true;
            } else if (attr.value("name", std::string{}) == "relu_flag" && attr.value("i", int64_t{0}) != 0) {
                relu_flag = true;
            }
        }

        op_dest.SetAttr("dtype", dtype);
        op_dest.SetAttr("sqrt_mode", sqrt_mode);
        op_dest.SetAttr("relu_flag", relu_flag);

        for (size_t i = 0; i < GetOnnxInputCount(op_dest); i++) {
            auto tensor = op_dest.GetInputDesc(i);
            tensor.SetOriginFormat(ge::FORMAT_NCHW);
            tensor.SetFormat(ge::FORMAT_NCHW);
            auto ret_x = op_dest.UpdateInputDesc(i, tensor);
            if (ret_x != ge::GRAPH_SUCCESS) {
                OP_LOGE("Dequant", "update input format failed.");
                return FAILED;
            }
        }
        for (size_t i = 0; i < GetOnnxOutputCount(op_dest); i++) {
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

    } catch (const nlohmann::json::exception& error) {
        OP_LOGE(GetOpName(op_src).c_str(), "ONNX JSON parse error: %s", error.what());
        return FAILED;
    } catch (const std::exception& error) {
        OP_LOGE(GetOpName(op_src).c_str(), "ONNX attribute error: %s", error.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_src).c_str(), "Unexpected ONNX attribute parsing error.");
        return FAILED;
    }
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
