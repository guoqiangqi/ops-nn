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
static const int32_t DTYPE_INT8 = 2;

static Status ParseParamsNpuGroupQuant(const ge::Operator& op_src, ge::Operator& op_dest)
{
    ge::DataType attrDstType = ge::DT_INT8;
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
                    // 对 dst_type 无 type 校验、无 break：仅按 name 命中即读 i 值，
                    // 同名属性重复出现时前者非法即失败（不读后面的值）。
                    if (attr.value("name", "") == "dst_type") {
                        // GE 序列化整数属性时会省略值为 0 的 "i" 字段，
                        // 此时 dst_type 实际值为 0，不能按默认值 DT_INT8 兜底。
                        int64_t iDstType = attr.contains("i") ? attr["i"].get<int64_t>() : 0;
                        if (iDstType != DTYPE_INT8) {
                            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                                GetOpName(op_dest).c_str(), "dst_type", std::to_string(iDstType).c_str(),
                                "the value of attr dst_type only supports 2 (DT_INT8) in this parser");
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
