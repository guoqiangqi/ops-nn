/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file nn_onnx_plugin_util.h
 * \brief ONNX 插件解耦后取"ONNX 节点声明的输入/输出个数"的最小 helper。
 */

#ifndef NN_FRAMEWORK_ONNX_PLUGIN_UTIL_H
#define NN_FRAMEWORK_ONNX_PLUGIN_UTIL_H

#include <cstddef>
#include <cstdint>
#include <vector>

#include "graph/operator.h"
#include "log/log.h"
#include "plugin_util.h"
#include "register/register_error_codes.h"

namespace domi {

// 统一从源算子取节点名。判断取名是否成功只看 GetName 的返回码，不看字符串内容：
// 节点名允许就是字符串 "None"，按字面量比对会把合法节点误判为取名失败。
// 取名失败时返回 FAILED，避免把空名字写进 name 属性、静默生成同名子图节点。
inline Status GetOpNameChecked(const ge::Operator& op, std::string& name)
{
    ge::AscendString op_name;
    if (op.GetName(op_name) != ge::GRAPH_SUCCESS || op_name.GetString() == nullptr) {
        OP_LOGE("OnnxPlugin", "get op name from source operator failed.");
        return FAILED;
    }
    name = op_name.GetString();
    return SUCCESS;
}

// 迁移前的 node->input_size() 在新接口下没有直接等价物：
// ParseParams 阶段 op_src 的输入/输出描述通常尚未挂接（GetInputsSize()/GetOutputsSize() 为 0），
// GE 会把 ONNX 节点的输入/输出"名字列表"作为 attribute "input"/"output" 挂在源 Operator 上，
// 列表长度即声明个数；取不到时回退到描述符计数（框架 UT 会显式挂接描述来覆盖这一分支）。
inline int GetOnnxInputCount(const ge::Operator& source)
{
    std::vector<ge::AscendString> names;
    if (source.GetAttr("input", names) == ge::GRAPH_SUCCESS) {
        return static_cast<int>(names.size());
    }
    return static_cast<int>(source.GetInputsSize());
}

inline int GetOnnxOutputCount(const ge::Operator& source)
{
    std::vector<ge::AscendString> names;
    if (source.GetAttr("output", names) == ge::GRAPH_SUCCESS) {
        return static_cast<int>(names.size());
    }
    return static_cast<int>(source.GetOutputsSize());
}

template <typename T>
inline ge::Tensor Vec2Tensor(std::vector<T>& vals, const std::vector<int64_t>& dims, ge::DataType dtype,
                             ge::Format format = ge::FORMAT_ND)
{
    ge::Shape shape(dims);
    ge::TensorDesc desc(shape, format, dtype);
    ge::Tensor tensor(desc, reinterpret_cast<uint8_t*>(vals.data()), vals.size() * sizeof(T));
    return tensor;
}

template <typename T>
inline ge::Tensor CreateScalar(T val, ge::DataType dtype, ge::Format format = ge::FORMAT_ND)
{
    std::vector<int64_t> dims_scalar = {};
    ge::Shape shape(dims_scalar);
    ge::TensorDesc desc(shape, format, dtype);
    ge::Tensor tensor(desc, reinterpret_cast<uint8_t*>(&val), sizeof(T));
    return tensor;
}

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

#endif // NN_FRAMEWORK_ONNX_PLUGIN_UTIL_H
