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

#include <cerrno>
#include <cstdlib>
#include <string>

#include "log/log.h"
#include "graph/ascend_string.h"

/* Local declaration of the runtime soc query: the framework plugin translation
 * units do not see the runtime headers. Redeclarable across TUs; several
 * plugins also carry their own copy of this block, which coexists safely.
 * NOTE: no RT_ERROR_NONE constant here -- plugin TUs with their own local
 * `static const int32_t RT_ERROR_NONE` would collide on redefinition. */
extern "C" {
typedef int32_t rtError_t;
rtError_t rtGetSocVersion(char* version, const uint32_t maxLen);
}

namespace domi {

inline bool StrToFloat(const std::string& str, float& value)
{
    if (str.empty()) {
        return false;
    }
    errno = 0;
    char* end_ptr = nullptr;
    const float parsed = std::strtof(str.c_str(), &end_ptr);
    if (end_ptr == str.c_str() || *end_ptr != '\0' || errno == ERANGE) {
        return false;
    }
    value = parsed;
    return true;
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

/* Query the runtime for the actual device soc (e.g. "Ascend950PR_957b") and
 * check whether it starts with the given prefix (family match, covering all
 * variants like 950PR/950DT). Query failure (no device context, e.g. offline
 * cross compilation) counts as no match, so callers fall back to their
 * legacy target. */
inline bool SocVersionStartsWith(const char* prefix)
{
    char socVersion[256] = {0};
    if (rtGetSocVersion(socVersion, sizeof(socVersion)) != 0) { /* RT_ERROR_NONE */
        return false;
    }
    return std::string(socVersion).rfind(prefix, 0) == 0;
}

/* Ascend950 family device check (950PR/950DT/...). */
inline bool IsAscend950Device()
{
    return SocVersionStartsWith("Ascend950");
}

} // namespace domi

#endif // FRAMEWORK_PLUGIN_UTIL_H
