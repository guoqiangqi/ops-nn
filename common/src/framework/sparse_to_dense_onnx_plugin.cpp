/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/operator.h"
#include "nn_plugin_json.h"
#include "register/register.h"
#include "op_nn_proto_extend.h"

namespace domi {
static Status ParseParamsSparseToDense(const ge::Operator& op_src, ge::Operator& op_dest)
{
    int validate_indices_int = 0;
    bool validate_indices = false;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.is_object() && attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (json& attr : attrs["attribute"]) {
                    if (!attr.is_object()) {
                        continue;
                    }
                    if (attr.value("name", "") == "validate_indices") {
                        validate_indices_int = static_cast<int>(attr.value("i", static_cast<int64_t>(0)));
                        validate_indices = validate_indices_int != 0;
                    }
                }
            }
        } catch (const nlohmann::json::exception& e) {
            OP_LOGE(GetOpName(op_dest).c_str(), "JSON parse error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE(GetOpName(op_dest).c_str(), "get unknown exception, please check attribute json.");
            return FAILED;
        }
    }
    op_dest.SetAttr("validate_indices", validate_indices);
    return SUCCESS;
}

REGISTER_CUSTOM_OP("SparseToDense")
    .FrameworkType(ONNX)
    .OriginOpType({"ai.onnx::8::SparseToDense", "ai.onnx::9::SparseToDense", "ai.onnx::10::SparseToDense",
                   "ai.onnx::11::SparseToDense", "ai.onnx::12::SparseToDense", "ai.onnx::13::SparseToDense",
                   "ai.onnx::14::SparseToDense", "ai.onnx::15::SparseToDense", "ai.onnx::16::SparseToDense",
                   "ai.onnx::17::SparseToDense", "ai.onnx::18::SparseToDense"})
    .ParseParamsByOperatorFn(ParseParamsSparseToDense)
    .ImplyType(ImplyType::TVM);
} // namespace domi
