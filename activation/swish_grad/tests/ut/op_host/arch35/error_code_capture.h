/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_NN_SWISH_GRAD_UT_ERROR_CODE_CAPTURE_H
#define OPS_NN_SWISH_GRAD_UT_ERROR_CODE_CAPTURE_H

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "base/err_msg.h"

namespace error_message {
struct CapturedError {
    std::string code;
    std::string detail;
};

inline std::vector<CapturedError>& CapturedErrors()
{
    static thread_local std::vector<CapturedError> errors;
    return errors;
}

inline void ResetCapture() { CapturedErrors().clear(); }

inline bool HasCode(const std::string& code)
{
    const auto& errors = CapturedErrors();
    return std::any_of(errors.begin(), errors.end(),
                       [&code](const CapturedError& error) { return error.code == code; });
}

inline std::string GetDetailForCode(const std::string& code)
{
    for (const auto& error : CapturedErrors()) {
        if (error.code == code) {
            return error.detail;
        }
    }
    return std::string();
}

inline std::string GetLastError()
{
    const auto& errors = CapturedErrors();
    return errors.empty() ? std::string() : errors.back().code;
}

inline const std::string& InternalErrorCode()
{
    static const std::string code = std::string("EZ9") + "999";
    return code;
}

__attribute__((weak)) int32_t ReportPredefinedErrMsg(const char* error_code, const std::vector<const char*>& key,
                                                     const std::vector<const char*>& value)
{
    std::string detail;
    const size_t num = std::min(key.size(), value.size());
    for (size_t i = 0; i < num; i++) {
        detail += std::string(key[i] == nullptr ? "" : key[i]) + "=" +
                  std::string(value[i] == nullptr ? "" : value[i]) + ";";
    }
    CapturedErrors().push_back({error_code == nullptr ? "" : error_code, detail});
    return 0;
}

__attribute__((weak)) int32_t ReportPredefinedErrMsg(const char* error_code)
{
    CapturedErrors().push_back({error_code == nullptr ? "" : error_code, ""});
    return 0;
}

__attribute__((weak)) int32_t ReportInnerErrMsg(const char*, const char*, uint32_t, const char* error_code,
                                                const char* format, ...)
{
    CapturedErrors().push_back({error_code == nullptr ? "" : error_code, format == nullptr ? "" : format});
    return 0;
}
} // namespace error_message

#endif // OPS_NN_SWISH_GRAD_UT_ERROR_CODE_CAPTURE_H
