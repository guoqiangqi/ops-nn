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
 * \file npu_scatter_onnx_plugin.cpp
 * \brief
 */

#include "nn_onnx_plugin_util.h"

namespace domi {
// Required attr judge
static const int REQ_ATTR_NUM = 1;

static Status ParseParamsNPUScatter(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        const auto& node = op_src;

        // The initialization of required attribute count
        int req_attr_count = 0;

        for (const auto& attr : GetOnnxAttributes(node)) {
            if (attr.value("name", std::string{}) == "dim" && attr.value("type", 0) == 2) {
                int dim = attr.value("i", int64_t{0});
                op_dest.SetAttr("dimension", dim);
                ++req_attr_count;
            }
        }

        // Node must have required attribute dim
        if (req_attr_count != REQ_ATTR_NUM) {
            OP_LOGE(GetOpName(op_dest).c_str(), "Node must have attr dim.");
            return FAILED;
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
