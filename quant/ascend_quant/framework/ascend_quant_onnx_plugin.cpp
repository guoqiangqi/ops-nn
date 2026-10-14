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
static void SetAttrFun(const ge::Operator& node, ge::Operator& op_dest)
{
    float scale = 0.0;
    float offset = 0.0;
    bool sqrtmode = false;
    int dtype = ge::DT_INT8;
    std::string round_mode = "Round";
    for (const auto& attr : GetOnnxAttributes(node)) {
        if (attr.value("name", std::string{}) == "scale" && attr.value("type", 0) == 1) {
            scale = GetOnnxFloat(attr);
        } else if (attr.value("name", std::string{}) == "offset" && attr.value("type", 0) == 1) {
            offset = GetOnnxFloat(attr);
        } else if (attr.value("name", std::string{}) == "round_mode" && attr.value("type", 0) == 3) {
            round_mode = attr.value("s", std::string{});
        } else if (attr.value("name", std::string{}) == "sqrt_mode" && attr.value("i", int64_t{0}) != 0) {
            sqrtmode = true;
        } else if (attr.value("name", std::string{}) == "dst_type") {
            std::string str_dst_type = attr.value("s", std::string{});
            int pos = str_dst_type.find_last_not_of(' ');
            if (pos != 0) {
                str_dst_type.erase(pos + 1);
            }
            if (str_dst_type == "INT16") {
                dtype = ge::DT_INT16;
            } else if (str_dst_type == "INT4") {
                dtype = ge::DT_INT4;
            }
        }
    }
    op_dest.SetAttr("dst_type", dtype);
    op_dest.SetAttr("scale", scale);
    op_dest.SetAttr("offset", offset);
    op_dest.SetAttr("sqrt_mode", sqrtmode);
    op_dest.SetAttr("round_mode", round_mode);
}

static Status ParseParamsAscendQuant(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        const auto& node = op_src;
        SetAttrFun(node, op_dest);

        for (size_t i = 0; i < GetOnnxInputCount(op_dest); i++) {
            auto tensor = op_dest.GetInputDesc(i);
            tensor.SetOriginFormat(ge::FORMAT_NCHW);
            tensor.SetFormat(ge::FORMAT_NCHW);
            auto ret_x = op_dest.UpdateInputDesc(i, tensor);
            if (ret_x != ge::GRAPH_SUCCESS) {
                OP_LOGE("Quant", "update input format failed.");
                return FAILED;
            }
        }
        for (size_t i = 0; i < GetOnnxOutputCount(op_dest); i++) {
            auto tensor = op_dest.GetOutputDesc(i);
            tensor.SetOriginFormat(ge::FORMAT_NCHW);
            tensor.SetFormat(ge::FORMAT_NCHW);
            auto ret_y = op_dest.UpdateOutputDesc(i, tensor);
            if (ret_y != ge::GRAPH_SUCCESS) {
                OP_LOGE("Quant", "update output format failed.");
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

// register AscendQuant op info to GE
REGISTER_CUSTOM_OP("AscendQuant")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::AscendQuant"), ge::AscendString("ai.onnx::9::AscendQuant"),
                   ge::AscendString("ai.onnx::10::AscendQuant"), ge::AscendString("ai.onnx::11::AscendQuant"),
                   ge::AscendString("ai.onnx::12::AscendQuant"), ge::AscendString("ai.onnx::13::AscendQuant"),
                   ge::AscendString("ai.onnx::14::AscendQuant"), ge::AscendString("ai.onnx::15::AscendQuant"),
                   ge::AscendString("ai.onnx::16::AscendQuant"), ge::AscendString("ai.onnx::17::AscendQuant"),
                   ge::AscendString("ai.onnx::18::AscendQuant"), ge::AscendString("ai.onnx::19::AscendQuant"),
                   ge::AscendString("ai.onnx::20::AscendQuant"), ge::AscendString("ai.onnx::21::AscendQuant"),
                   ge::AscendString("ai.onnx::22::AscendQuant")})
    .ParseParamsByOperatorFn(ParseParamsAscendQuant)
    .ImplyType(ImplyType::TVM);
} // namespace domi
