/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file plugin_util.h
 * \brief
 */

#ifndef FRAMEWORK_PLUGIN_UTIL_H
#define FRAMEWORK_PLUGIN_UTIL_H

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <set>
#include <string>

#include "log/log.h"
#include "graph/ascend_string.h"
#include "acl/acl_base_rt.h" /* aclrtGetSocName */

namespace domi {

inline bool StrToFloat(const std::string& str, float& value)
{
    if (str.empty()) {
        return false;
    }
    errno = 0;
    char* end_ptr = nullptr;
    const float parsed = std::strtof(str.c_str(), &end_ptr);
    if (end_ptr == str.c_str() || *end_ptr != '\0') {
        return false;
    }
    // 结果下溢到次正规数或 0 时 glibc 也会置 ERANGE，但那仍是可表示的 FP32 值；
    // 只有上溢到 ±HUGE_VALF 才真正不可表示。迁移前直接取属性里的 float，没有这条拒绝路径。
    if (errno == ERANGE && (parsed == HUGE_VALF || parsed == -HUGE_VALF)) {
        return false;
    }
    value = parsed;
    return true;
}

/*!
 * \brief 还原属性 JSON 中字符串的 protobuf CEscape 转义。
 *
 * 框架把 ONNX 属性里的字符串按 protobuf 的 CEscape 规则转义后放进属性 JSON，迁移前的
 * attr.s() 拿到的是原始字节。会携带任意字节的属性值（如 raw_data、路径和名称类）必须还原；
 * 仅由 ONNX 枚举标识符组成、字符集为 [A-Za-z0-9_] 的属性无需还原，因为 CEscape 不会产生转义。
 * 支持 \n \r \t \v \f \a \b \\ \' \" \?、三位八进制 \ooo 与 \xHH 十六进制。
 */
inline std::string UnescapeOnnxString(const std::string& str)
{
    std::string out;
    out.reserve(str.size());
    for (size_t i = 0U; i < str.size(); ++i) {
        const char ch = str[i];
        if (ch != '\\' || i + 1U >= str.size()) {
            out.push_back(ch);
            continue;
        }
        const char esc = str[++i];
        switch (esc) {
            case 'n':
                out.push_back('\n');
                break;
            case 'r':
                out.push_back('\r');
                break;
            case 't':
                out.push_back('\t');
                break;
            case 'v':
                out.push_back('\v');
                break;
            case 'f':
                out.push_back('\f');
                break;
            case 'a':
                out.push_back('\a');
                break;
            case 'b':
                out.push_back('\b');
                break;
            case '\\':
                out.push_back('\\');
                break;
            case '\'':
                out.push_back('\'');
                break;
            case '"':
                out.push_back('"');
                break;
            case '?':
                out.push_back('?');
                break;
            case 'x': {
                int value = 0;
                size_t digits = 0U;
                while (i + 1U < str.size() && digits < 2U &&
                       std::isxdigit(static_cast<unsigned char>(str[i + 1U])) != 0) {
                    const char hex = str[++i];
                    if (hex >= '0' && hex <= '9') {
                        value = value * 16 + (hex - '0');
                    } else if (hex >= 'a' && hex <= 'f') {
                        value = value * 16 + (hex - 'a' + 10);
                    } else {
                        value = value * 16 + (hex - 'A' + 10);
                    }
                    ++digits;
                }
                if (digits == 0U) {
                    out.push_back('\\');
                    out.push_back('x');
                } else {
                    out.push_back(static_cast<char>(value));
                }
                break;
            }
            default: {
                if (esc >= '0' && esc <= '7') {
                    int value = esc - '0';
                    size_t digits = 1U;
                    while (i + 1U < str.size() && digits < 3U && str[i + 1U] >= '0' && str[i + 1U] <= '7') {
                        value = value * 8 + (str[++i] - '0');
                        ++digits;
                    }
                    out.push_back(static_cast<char>(value & 0xFF));
                } else {
                    out.push_back('\\');
                    out.push_back(esc);
                }
                break;
            }
        }
    }
    return out;
}

template <typename T>
inline std::string GetOpName(const T& op)
{
    ge::AscendString op_ascend_name;
    ge::graphStatus ret = op.GetName(op_ascend_name);
    if (ret != ge::GRAPH_SUCCESS) {
        std::string op_name = "None";
        return op_name;
    }
    return op_ascend_name.GetString();
}

/**
 * 判断是否应将TF算子映射到本仓Inplace实现（按SoC前缀白名单判定，查询失败视为否）
 */
inline bool ShouldUseInplaceOpMapping()
{
    const char* const socName = aclrtGetSocName();
    if (socName == nullptr) { /* 查询失败保守回退 */
        return false;
    }
    const std::string soc(socName);
    const static std::set<std::string> inplaceSocPrefixes = {"Ascend950"};
    return std::find_if(inplaceSocPrefixes.begin(), inplaceSocPrefixes.end(), [&soc](const auto& prefix) {
               return soc.compare(0, prefix.size(), prefix) == 0;
           }) != inplaceSocPrefixes.end();
}

} // namespace domi

#endif // FRAMEWORK_PLUGIN_UTIL_H
