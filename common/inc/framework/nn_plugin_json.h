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

#include "graph/tensor.h"
#include "nlohmann/json.hpp"
#include "plugin_util.h"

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
} // namespace domi

#endif // FRAMEWORK_NN_PLUGIN_JSON_H
