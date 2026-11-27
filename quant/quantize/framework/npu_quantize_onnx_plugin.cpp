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

static const int dtype_int8 = 2;
static const int dtype_int32 = 3;
static const int32_t ATTR_TYPE_INT = 2;

static Status ParseParamsNpuQuantize(const ge::Operator& op_src, ge::Operator& op_dest)
{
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
                    const std::string attr_name = attr.value("name", "");
                    // 属性 type 与算子声明不符（非 INT）时按缺失处理，不写属性
                    const int32_t attr_type = attr.contains("type") ? attr["type"].get<int32_t>() : 0;
                    if (attr_name == "axis" && attr_type == ATTR_TYPE_INT) {
                        // GE 序列化整数属性时会省略值为 0 的 "i" 字段，此时取值为 0
                        int axis = attr.contains("i") ? static_cast<int>(attr["i"].get<int64_t>()) : 0;
                        op_dest.SetAttr("axis", axis);
                    } else if (attr_name == "dtype" && attr_type == ATTR_TYPE_INT) {
                        // 同 axis：属性存在而 "i" 键缺省时取 0，落 else 分支
                        int dtype = attr.contains("i") ? static_cast<int>(attr["i"].get<int64_t>()) : 0;
                        if (dtype == dtype_int8) {
                            op_dest.SetAttr("dtype", "torch.qint8");
                        } else if (dtype == dtype_int32) {
                            op_dest.SetAttr("dtype", "torch.qint32");
                        } else {
                            op_dest.SetAttr("dtype", "torch.quint8");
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

    return SUCCESS;
}

REGISTER_CUSTOM_OP("Quantize")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("npu::1::NPUQuantize"), ge::AscendString("ai.onnx::11::NPUQuantize"),
                   ge::AscendString("ai.onnx::12::NPUQuantize"), ge::AscendString("ai.onnx::13::NPUQuantize"),
                   ge::AscendString("ai.onnx::14::NPUQuantize"), ge::AscendString("ai.onnx::15::NPUQuantize"),
                   ge::AscendString("ai.onnx::16::NPUQuantize"), ge::AscendString("ai.onnx::17::NPUQuantize"),
                   ge::AscendString("ai.onnx::18::NPUQuantize")})
    .ParseParamsByOperatorFn(ParseParamsNpuQuantize)
    .ImplyType(ImplyType::TVM);
} // namespace domi
