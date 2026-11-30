/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file scatter_onnx_plugin.cpp
 * \brief
 */

#include "plugin_util.h"
#include "base/err_msg.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"

namespace domi {
using json = nlohmann::json;

// Required attr judge
static const int REQ_ATTR_NUM = 1;

// 对应 ONNX AttributeProto::INT
static constexpr int64_t ONNX_ATTRIBUTE_TYPE_INT = 2;

static Status ParseParamsNPUScatter(const ge::Operator& op_src, ge::Operator& op_dest)
{
    // The initialization of required attribute count
    int req_attr_count = 0;
    bool has_dim_attr = false;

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
                    if (attr_name != "dim") {
                        continue;
                    }
                    has_dim_attr = true;
                    // 属性 type 为 ONNX AttributeProto::INT 时才参与解析，类型不符按缺失处理
                    if (!attr.contains("type") || attr["type"].get<int64_t>() != ONNX_ATTRIBUTE_TYPE_INT) {
                        continue;
                    }
                    // proto3 序列化会省略值为 0 的 "i" 字段，此时 dim 实际值为 0
                    int dim = attr.contains("i") ? static_cast<int>(attr["i"].get<int64_t>()) : 0;
                    op_dest.SetAttr("dimension", dim);
                    ++req_attr_count;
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

    // Node must have required attribute dim
    if (req_attr_count != REQ_ATTR_NUM) {
        std::string reason = has_dim_attr ? "The attribute 'dim' of the ONNX node must be a single INT attribute" :
                                            "The required INT attribute 'dim' is missing from the ONNX node";
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(GetOpName(op_dest).c_str(), "dim", reason.c_str());
        return FAILED;
    }

    return SUCCESS;
}

// register Scatter op info to GE
REGISTER_CUSTOM_OP("ArgMaxGrad")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("npu::1::NPUScatter"), ge::AscendString("ai.onnx::11::NPUScatter"),
                   ge::AscendString("ai.onnx::12::NPUScatter"), ge::AscendString("ai.onnx::13::NPUScatter"),
                   ge::AscendString("ai.onnx::14::NPUScatter"), ge::AscendString("ai.onnx::15::NPUScatter"),
                   ge::AscendString("ai.onnx::16::NPUScatter"), ge::AscendString("ai.onnx::17::NPUScatter"),
                   ge::AscendString("ai.onnx::18::NPUScatter")})
    .ParseParamsByOperatorFn(ParseParamsNPUScatter)
    .ImplyType(ImplyType::TVM);
} // namespace domi
