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
 * ile nn_onnx_plugin_util.h
 * rief ONNX 插件解耦后取"ONNX 节点声明的输入/输出个数"的最小 helper。
 */

#ifndef NN_FRAMEWORK_ONNX_PLUGIN_UTIL_H
#define NN_FRAMEWORK_ONNX_PLUGIN_UTIL_H

#include <vector>

#include "graph/operator.h"

namespace domi {

// 迁移前的 node->input_size() 在新接口下没有直接等价物：
// ParseParams 阶段 op_src 的输入/输出描述尚未挂接，GetInputsSize()/GetOutputsSize() 恒为 0。
// GE 会把 ONNX 节点的输入/输出"名字列表"作为 attribute "input"/"output" 挂在源 Operator 上，
// 列表长度即声明个数；取不到时再回退到描述符计数。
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

} // namespace domi

#endif // NN_FRAMEWORK_ONNX_PLUGIN_UTIL_H
