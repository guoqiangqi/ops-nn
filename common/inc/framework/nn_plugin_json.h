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

#include "nlohmann/json.hpp"
#include "plugin_util.h"

namespace domi {
using json = nlohmann::json;

// GE 序列化 onnx 标量浮点属性（"f" 键）存在两种形态：字符串（约 6 位有效数字）或数字（全精度），
// 读取时两种形态均需接受，否则合法输入会被误判为解析失败。
inline bool JsonValToFloat(const json& value, float& out)
{
    if (value.is_string()) {
        return StrToFloat(value.get<std::string>(), out);
    }
    if (value.is_number()) {
        out = value.get<float>();
        return true;
    }
    return false;
}
} // namespace domi

#endif // FRAMEWORK_NN_PLUGIN_JSON_H
