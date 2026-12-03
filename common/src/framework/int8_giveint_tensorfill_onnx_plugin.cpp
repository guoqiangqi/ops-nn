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
            const char* attrs_cstr = attrs_string.GetString();
            if (attrs_cstr == nullptr) {
                return FAILED;
            }
            json attrs = json::parse(attrs_cstr);
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                // 逐条扫描全部属性、不校验 type、命中后不 break：同名属性重复出现时元素累计追加
                for (json& attr : attrs["attribute"]) {
                    if (!attr.is_object()) {
                        continue;
                    }
                    if (attr.value("name", "") == "values") {
                        // GE 序列化 ints 属性时会省略空列表的 "ints" 字段，此时等价于空列表
                        if (attr.contains("ints") && attr["ints"].is_array()) {
                            for (const json& value : attr["ints"]) {
                                vals.push_back(static_cast<int32_t>(value.get<int64_t>()));
                            }
                        }
                    } else if (attr.value("name", "") == "shape") {
                        if (attr.contains("ints") && attr["ints"].is_array()) {
                            for (const json& value : attr["ints"]) {
                                dims.push_back(value.get<int64_t>());
                            }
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

    if (vals.empty()) {
        OP_LOGE("ParseParamsInt8GivenIntTensorFill", "Must have attr values");
        return FAILED;
    }

    if (dims.empty()) {
        dims.push_back(static_cast<int64_t>(vals.size()));
    }

    // 等价于 Vec2Tensor(vals, dims, ge::DT_INT32)：FORMAT_ND 的 int32 张量
    ge::Shape shape(dims);
    ge::TensorDesc tensor_desc(shape, ge::FORMAT_ND, ge::DT_INT32);
    ge::Tensor value_tensor(tensor_desc, reinterpret_cast<uint8_t*>(vals.data()), vals.size() * sizeof(int32_t));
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
