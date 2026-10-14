/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"

namespace domi {
using json = nlohmann::json;
static const int32_t DTYPE_INT8 = 2;

static Status ParseParamsNpuGroupQuant(const ge::Operator& op_src, ge::Operator& op_dest)
{
    ge::DataType attrDstType = ge::DT_INT8;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (const json& attr : attrs["attribute"]) {
                    // 迁移前仅按 name 命中（不校验 attr type），i 键缺省（proto3 省略零值）按 0 读取
                    if (attr.value("name", "") == "dst_type") {
                        int32_t iDstType = static_cast<int32_t>(attr.value("i", static_cast<int64_t>(0)));
                        if (iDstType != DTYPE_INT8) {
                            OP_LOGE(GetOpName(op_dest).c_str(), "attr dst_type only support 2(int8)");
                            return FAILED;
                        }
                        attrDstType = static_cast<ge::DataType>(iDstType);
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
    op_dest.SetAttr("dst_type", attrDstType);

    return SUCCESS;
}

// register GroupQuant op info to GE
REGISTER_CUSTOM_OP("GroupQuant")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("npu::1::NPUGroupQuant"), ge::AscendString("ai.onnx::8::NPUGroupQuant"),
                   ge::AscendString("ai.onnx::9::NPUGroupQuant"), ge::AscendString("ai.onnx::10::NPUGroupQuant"),
                   ge::AscendString("ai.onnx::11::NPUGroupQuant"), ge::AscendString("ai.onnx::12::NPUGroupQuant"),
                   ge::AscendString("ai.onnx::13::NPUGroupQuant"), ge::AscendString("ai.onnx::14::NPUGroupQuant"),
                   ge::AscendString("ai.onnx::15::NPUGroupQuant"), ge::AscendString("ai.onnx::16::NPUGroupQuant"),
                   ge::AscendString("ai.onnx::17::NPUGroupQuant"), ge::AscendString("ai.onnx::18::NPUGroupQuant")})
    .ParseParamsByOperatorFn(ParseParamsNpuGroupQuant)
    .ImplyType(ImplyType::TVM);
} // namespace domi
