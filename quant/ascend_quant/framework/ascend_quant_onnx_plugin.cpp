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
const int kTypeFloat = 1;
const int kTypeString = 3;

// 解析 attribute JSON 并写出量化属性；解耦后由 op_src 读取属性，解析失败返回 FAILED
static Status SetAttrFun(const ge::Operator& op_src, ge::Operator& op_dest)
{
    float scale = 0.0;
    float offset = 0.0;
    bool sqrtmode = false;
    int dtype = ge::DT_INT8;
    std::string round_mode = "Round";
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (const json& attr : attrs["attribute"]) {
                    if (attr.value("name", "") == "scale" && attr.value("type", 0) == kTypeFloat) {
                        if (attr.contains("f")) {
                            // float type in json has accuracy loss, so we use string type to store it
                            std::string scale_str = attr["f"];
                            if (!StrToFloat(scale_str, scale)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid scale value: %s",
                                        scale_str.c_str());
                                return FAILED;
                            }
                        } else {
                            // GE 序列化 float 属性时会省略值为 0 的 "f" 字段，此时 scale 实际值为 0
                            scale = 0.0f;
                        }
                    } else if (attr.value("name", "") == "offset" && attr.value("type", 0) == kTypeFloat) {
                        if (attr.contains("f")) {
                            // float type in json has accuracy loss, so we use string type to store it
                            std::string offset_str = attr["f"];
                            if (!StrToFloat(offset_str, offset)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid offset value: %s",
                                        offset_str.c_str());
                                return FAILED;
                            }
                        } else {
                            // "f" 字段缺省时 offset 实际值为 0
                            offset = 0.0f;
                        }
                    } else if (attr.value("name", "") == "round_mode" && attr.value("type", 0) == kTypeString) {
                        round_mode = attr.value("s", "");
                    } else if (attr.value("name", "") == "sqrt_mode" &&
                               attr.value("i", static_cast<int64_t>(0)) != 0) {
                        sqrtmode = true;
                    } else if (attr.value("name", "") == "dst_type") {
                        std::string str_dst_type = attr.value("s", "");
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
            }
        } catch (const nlohmann::json::exception& e) {
            OP_LOGE(GetOpName(op_dest).c_str(), "JSON parse error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE(GetOpName(op_dest).c_str(), "get unknown exception, please check compile info json.");
            return FAILED;
        }
    }
    op_dest.SetAttr("dst_type", dtype);
    op_dest.SetAttr("scale", scale);
    op_dest.SetAttr("offset", offset);
    op_dest.SetAttr("sqrt_mode", sqrtmode);
    op_dest.SetAttr("round_mode", round_mode);
    return SUCCESS;
}

static Status ParseParamsAscendQuant(const ge::Operator& op_src, ge::Operator& op_dest)
{
    if (SetAttrFun(op_src, op_dest) != SUCCESS) {
        return FAILED;
    }

    for (size_t i = 0; i < op_dest.GetInputsSize(); i++) {
        auto tensor = op_dest.GetInputDesc(i);
        tensor.SetOriginFormat(ge::FORMAT_NCHW);
        tensor.SetFormat(ge::FORMAT_NCHW);
        auto ret_x = op_dest.UpdateInputDesc(i, tensor);
        if (ret_x != ge::GRAPH_SUCCESS) {
            OP_LOGE("Quant", "update input format failed.");
            return FAILED;
        }
    }
    for (size_t i = 0; i < op_dest.GetOutputsSize(); i++) {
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
