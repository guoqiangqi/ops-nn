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

using namespace std;
using namespace ge;
using ge::Operator;
namespace domi {

static Status ParseParamsInt8GivenIntTensorFill(const ge::Operator& op_src, ge::Operator& op_dest)
{
    std::vector<int32_t> vals;
    std::vector<int64_t> dims;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.is_object() && attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (json& attr : attrs["attribute"]) {
                    if (!attr.is_object()) {
                        continue;
                    }
                    const json ints_arr = (attr.contains("ints") && attr["ints"].is_array()) ? attr["ints"] :
                                                                                               json::array();
                    if (attr.value("name", "") == "values") {
                        for (const auto& v : ints_arr) {
                            vals.push_back(static_cast<int32_t>(v.get<int64_t>()));
                        }
                    } else if (attr.value("name", "") == "shape") {
                        for (const auto& v : ints_arr) {
                            dims.push_back(v.get<int64_t>());
                        }
                    }
                }
            }
        } catch (const nlohmann::json::exception& e) {
            OP_LOGE("ParseParamsInt8GivenIntTensorFill", "JSON parse error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE("ParseParamsInt8GivenIntTensorFill", "get unknown exception, please check attribute json.");
            return FAILED;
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
