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

using namespace std;
using namespace ge;
using ge::Operator;
namespace domi {
static Status ParseParamsInt8GivenIntTensorFill(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        const auto& node = op_src;

        std::vector<int32_t> vals;
        std::vector<int64_t> dims;
        for (auto& attr : GetOnnxAttributes(node)) {
            if (attr.value("name", std::string{}) == "values") {
                int num = static_cast<int>(GetOnnxInts(attr).size());
                for (int i = 0; i < num; ++i) {
                    vals.push_back(attr.at("ints").at(i).get<int64_t>());
                }
            } else if (attr.value("name", std::string{}) == "shape") {
                int num = static_cast<int>(GetOnnxInts(attr).size());
                for (int i = 0; i < num; ++i) {
                    dims.push_back(attr.at("ints").at(i).get<int64_t>());
                }
            }
        }

        if (vals.empty()) {
            OP_LOGE("ParseParamsInt8GivenIntTensorFill", "Must have attr values");
            return FAILED;
        }

        if (dims.empty()) {
            dims.push_back((int64_t)vals.size());
        }

        ge::Tensor value_tensor = Vec2Tensor(vals, dims, ge::DT_INT32);
        op_dest.SetAttr("value", value_tensor);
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

REGISTER_CUSTOM_OP("Constant")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::Int8GivenIntTensorFill"),
                   ge::AscendString("ai.onnx::9::Int8GivenIntTensorFill"),
                   ge::AscendString("ai.onnx::10::Int8GivenIntTensorFill"),
                   ge::AscendString("ai.onnx::11::Int8GivenIntTensorFill"),
                   ge::AscendString("ai.onnx::12::Int8GivenIntTensorFill"),
                   ge::AscendString("ai.onnx::13::Int8GivenIntTensorFill"),
                   ge::AscendString("ai.onnx::14::Int8GivenIntTensorFill"),
                   ge::AscendString("ai.onnx::15::Int8GivenIntTensorFill"),
                   ge::AscendString("ai.onnx::16::Int8GivenIntTensorFill")})
    .ParseParamsByOperatorFn(ParseParamsInt8GivenIntTensorFill)
    .ImplyType(ImplyType::TVM);
} // namespace domi
