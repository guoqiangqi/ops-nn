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
#include "op_nn_proto_extend.h"

namespace domi {
static Status ParseParamsSparseToDense(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        const auto& node = op_src;

        int validate_indices_int = 0;
        bool validate_indices = false;
        for (const auto& attr : GetOnnxAttributes(node)) {
            if (attr.value("name", std::string{}) == "validate_indices") {
                validate_indices_int = attr.value("i", int64_t{0});
                validate_indices = validate_indices_int != 0;
            }
        }

        op_dest.SetAttr("validate_indices", validate_indices);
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

REGISTER_CUSTOM_OP("SparseToDense")
    .FrameworkType(ONNX)
    .OriginOpType({"ai.onnx::8::SparseToDense", "ai.onnx::9::SparseToDense", "ai.onnx::10::SparseToDense",
                   "ai.onnx::11::SparseToDense", "ai.onnx::12::SparseToDense", "ai.onnx::13::SparseToDense",
                   "ai.onnx::14::SparseToDense", "ai.onnx::15::SparseToDense", "ai.onnx::16::SparseToDense",
                   "ai.onnx::17::SparseToDense", "ai.onnx::18::SparseToDense"})
    .ParseParamsByOperatorFn(ParseParamsSparseToDense)
    .ImplyType(ImplyType::TVM);
} // namespace domi
