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

static Status ParseParamsAscendRequant(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        const auto& node = op_src;

        bool relu_flag = false;
        for (const auto& attr : GetOnnxAttributes(node)) {
            if (attr.value("name", std::string{}) == "relu_flag" && attr.value("i", int64_t{0}) != 0) {
                relu_flag = true;
                break;
            }
        }

        op_dest.SetAttr("relu_flag", relu_flag);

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

// register AscendRequant op info to GE
REGISTER_CUSTOM_OP("AscendRequant")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::AscendRequant"), ge::AscendString("ai.onnx::9::AscendRequant"),
                   ge::AscendString("ai.onnx::10::AscendRequant"), ge::AscendString("ai.onnx::11::AscendRequant"),
                   ge::AscendString("ai.onnx::12::AscendRequant"), ge::AscendString("ai.onnx::13::AscendRequant"),
                   ge::AscendString("ai.onnx::14::AscendRequant"), ge::AscendString("ai.onnx::15::AscendRequant"),
                   ge::AscendString("ai.onnx::16::AscendRequant"), ge::AscendString("ai.onnx::17::AscendRequant"),
                   ge::AscendString("ai.onnx::18::AscendRequant"), ge::AscendString("ai.onnx::19::AscendRequant"),
                   ge::AscendString("ai.onnx::20::AscendRequant"), ge::AscendString("ai.onnx::21::AscendRequant"),
                   ge::AscendString("ai.onnx::22::AscendRequant")})
    .ParseParamsByOperatorFn(ParseParamsAscendRequant)
    .ImplyType(ImplyType::TVM);
} // namespace domi
