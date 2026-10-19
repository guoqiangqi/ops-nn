/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file nn_plugin_json.h
 * \brief ops-nn onnx 插件解析 attribute JSON 的公共读取工具
 */

#ifndef FRAMEWORK_NN_PLUGIN_JSON_H
#define FRAMEWORK_NN_PLUGIN_JSON_H

#include <string>
#include <vector>

#include "graph/operator_reg.h"
#include "graph/tensor.h"
#include "nlohmann/json.hpp"
#include "plugin_util.h"
#include "register/register.h"
#include "stub_ops.h"

namespace domi {
using json = nlohmann::json;

// GE 序列化 onnx 标量浮点属性（"f" 键）按字符串承载（与仓内已迁移参考实现一致，
// 如 bounding_box_decode）；非字符串形态（与承载约定不符）或非法数值返回 false，
// 调用方按 FAILED 处理。
inline bool JsonValToFloat(const json& value, float& out)
{
    if (value.is_string()) {
        return StrToFloat(value.get<std::string>(), out);
    }
    return false;
}

// 构造标量常量张量（自 onnx_common.h 原样迁移，protobuf 无关）
template <typename T>
inline ge::Tensor CreateScalar(T val, ge::DataType dtype, ge::Format format = ge::FORMAT_ND)
{
    std::vector<int64_t> dims_scalar = {};
    ge::Shape shape(dims_scalar);
    ge::TensorDesc desc(shape, format, dtype);
    ge::Tensor tensor(desc, reinterpret_cast<uint8_t*>(&val), sizeof(T));
    return tensor;
}

// 构造一维以上常量张量（自 onnx_common.h 原样迁移，protobuf 无关）
template <typename T>
inline ge::Tensor Vec2Tensor(std::vector<T>& vals, const std::vector<int64_t>& dims, ge::DataType dtype,
                             ge::Format format = ge::FORMAT_ND)
{
    ge::Shape shape(dims);
    ge::TensorDesc desc(shape, format, dtype);
    ge::Tensor tensor(desc, reinterpret_cast<uint8_t*>(vals.data()), vals.size() * sizeof(T));
    return tensor;
}

// 回写输入/输出 format（自 onnx_common.h 原样迁移，protobuf 无关）
inline Status ChangeFormatFromOnnx(ge::Operator& op, const int idx, ge::Format format, bool is_input)
{
    if (is_input) {
        ge::TensorDesc org_tensor = op.GetInputDesc(idx);
        org_tensor.SetOriginFormat(format);
        org_tensor.SetFormat(format);
        auto ret = op.UpdateInputDesc(idx, org_tensor);
        if (ret != ge::GRAPH_SUCCESS) {
            OP_LOGE(GetOpName(op).c_str(), "change input format failed.");
            return FAILED;
        }
    } else {
        ge::TensorDesc org_tensor_y = op.GetOutputDesc(idx);
        org_tensor_y.SetOriginFormat(format);
        org_tensor_y.SetFormat(format);
        auto ret_y = op.UpdateOutputDesc(idx, org_tensor_y);
        if (ret_y != ge::GRAPH_SUCCESS) {
            OP_LOGE(GetOpName(op).c_str(), "change output format failed.");
            return FAILED;
        }
    }
    return SUCCESS;
}
} // namespace domi

#endif // FRAMEWORK_NN_PLUGIN_JSON_H
