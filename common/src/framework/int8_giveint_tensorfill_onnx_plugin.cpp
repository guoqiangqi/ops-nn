/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * You should have received a copy of the License along with this program.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE,
 * See the License in the root of the software repository for the full text of the License.
 */

#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"

using namespace std;
using namespace ge;
using ge::Operator;
namespace domi {
using json = nlohmann::json;

static Status ParseParamsInt8GivenIntTensorFill(const ge::Operator& op_src, ge::Operator& op_dest)
{
    std::vector<int32_t> vals;
    std::vector<int64_t> dims;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (const json& attr : attrs["attribute"]) {
                    const std::string attr_name = attr.value("name", "");
                    if (attr_name == "values") {
                        // 原实现不校验 type：ints 键缺省（类型不符/空）按空列表处理
                        const std::vector<int64_t> ints = attr.value("ints", std::vector<int64_t>{});
                        for (const int64_t v : ints) {
                            vals.push_back(static_cast<int32_t>(v));
                        }
                    } else if (attr_name == "shape") {
                        const std::vector<int64_t> ints = attr.value("ints", std::vector<int64_t>{});
                        for (const int64_t v : ints) {
                            dims.push_back(v);
                        }
                    }
                }
            }
        } catch (const nlohmann::json::exception& e) {
            OP_LOGE("ParseParamsInt8GivenIntTensorFill", "JSON parse error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE("ParseParamsInt8GivenIntTensorFill", "get unknown exception, please check compile info json.");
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
