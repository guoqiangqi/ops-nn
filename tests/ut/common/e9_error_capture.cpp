/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "e9_error_capture.h"

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <dlfcn.h>
#include <utility>

namespace {
thread_local e9::test::E9ErrorCapture* currentCapture = nullptr;

std::string CopyString(const char* text) { return text == nullptr ? std::string() : std::string(text); }

std::string FormatMessage(const char* format, va_list arguments)
{
    if (format == nullptr) {
        return {};
    }
    va_list copy;
    va_copy(copy, arguments);
    const int length = std::vsnprintf(nullptr, 0, format, copy);
    va_end(copy);
    if (length < 0) {
        return format;
    }
    std::vector<char> buffer(static_cast<size_t>(length) + 1U);
    std::vsnprintf(buffer.data(), buffer.size(), format, arguments);
    return {buffer.data(), static_cast<size_t>(length)};
}

// Resolve the original overload by its actual exported symbol rather than hard-coding a C++
// mangled name. Missing SDK functions retain a failure result instead of silently succeeding.
template <typename Function>
Function Original(Function replacement)
{
    Dl_info information{};
    if (dladdr(reinterpret_cast<void*>(replacement), &information) == 0 || information.dli_sname == nullptr) {
        return nullptr;
    }
    return reinterpret_cast<Function>(dlsym(RTLD_NEXT, information.dli_sname));
}
} // namespace

namespace e9::test {
std::string ErrorReport::Value(const std::string& key) const
{
    for (size_t i = 0; i < keys.size() && i < values.size(); ++i) {
        if (keys[i] == key) {
            return values[i];
        }
    }
    return {};
}

E9ErrorCapture::E9ErrorCapture() : previous_(currentCapture) { currentCapture = this; }

E9ErrorCapture::~E9ErrorCapture() { currentCapture = previous_; }

bool detail::CaptureReport(const char* code, const std::vector<const char*>& keys,
                           const std::vector<const char*>& values)
{
    if (currentCapture == nullptr) {
        return false;
    }
    ErrorReport report;
    report.code = CopyString(code);
    for (const char* key : keys) {
        report.keys.push_back(CopyString(key));
    }
    for (const char* value : values) {
        report.values.push_back(CopyString(value));
    }
    currentCapture->reports_.push_back(std::move(report));
    return true;
}
} // namespace e9::test

// SDK declarations in base/err_msg.h carry WEAK_SYMBOL. Define the same ABI here without
// inheriting that attribute, so one strong definition in each UT executable observes calls
// from both compiled operator objects and linked opapi shared libraries.
namespace error_message {
__attribute__((visibility("default"))) int32_t ReportPredefinedErrMsg(const char* code,
                                                                      const std::vector<const char*>& keys,
                                                                      const std::vector<const char*>& values)
{
    if (e9::test::detail::CaptureReport(code, keys, values)) {
        return 0;
    }
    using Function = int32_t (*)(const char*, const std::vector<const char*>&, const std::vector<const char*>&);
    static const Function original = Original(static_cast<Function>(&ReportPredefinedErrMsg));
    return original == nullptr ? -1 : original(code, keys, values);
}

__attribute__((visibility("default"))) int32_t ReportPredefinedErrMsg(const char* code)
{
    if (e9::test::detail::CaptureReport(code, {}, {})) {
        return 0;
    }
    using Function = int32_t (*)(const char*);
    static const Function original = Original(static_cast<Function>(&ReportPredefinedErrMsg));
    return original == nullptr ? -1 : original(code);
}

__attribute__((visibility("default"))) int32_t ReportInnerErrMsg(const char* file, const char* function, uint32_t line,
                                                                 const char* code, const char* format, ...)
{
    va_list arguments;
    va_start(arguments, format);
    const std::string message = FormatMessage(format, arguments);
    va_end(arguments);
    const std::string lineText = std::to_string(line);
    if (e9::test::detail::CaptureReport(code, {"file", "function", "line", "message"},
                                        {file, function, lineText.c_str(), message.c_str()})) {
        return 0;
    }
    using Function = int32_t (*)(const char*, const char*, uint32_t, const char*, const char*, ...);
    static const Function original = Original(static_cast<Function>(&ReportInnerErrMsg));
    return original == nullptr ? -1 : original(file, function, line, code, "%s", message.c_str());
}

__attribute__((visibility("default"))) int32_t ReportUserDefinedErrMsg(const char* code, const char* format, ...)
{
    va_list arguments;
    va_start(arguments, format);
    const std::string message = FormatMessage(format, arguments);
    va_end(arguments);
    if (e9::test::detail::CaptureReport(code, {"message"}, {message.c_str()})) {
        return 0;
    }
    using Function = int32_t (*)(const char*, const char*, ...);
    static const Function original = Original(static_cast<Function>(&ReportUserDefinedErrMsg));
    return original == nullptr ? -1 : original(code, "%s", message.c_str());
}
} // namespace error_message
