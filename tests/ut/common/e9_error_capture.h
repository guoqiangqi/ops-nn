/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_NN_TESTS_UT_COMMON_E9_ERROR_CAPTURE_H
#define OPS_NN_TESTS_UT_COMMON_E9_ERROR_CAPTURE_H

#include <string>
#include <vector>

namespace e9::test {
struct ErrorReport {
    std::string code;
    std::vector<std::string> keys;
    std::vector<std::string> values;

    std::string Value(const std::string& key) const;
};

namespace detail {
bool CaptureReport(const char* code, const std::vector<const char*>& keys, const std::vector<const char*>& values);
}

// Captures the SDK reporting ABI on this thread while the real production entry point runs.
// It does not replace operator macros or helpers. Outside a capture scope the SDK handles reports.
// Inputs/context construction should precede this scope so unrelated setup reports are excluded.
class E9ErrorCapture {
public:
    E9ErrorCapture();
    ~E9ErrorCapture();
    E9ErrorCapture(const E9ErrorCapture&) = delete;
    E9ErrorCapture& operator=(const E9ErrorCapture&) = delete;

    const std::vector<ErrorReport>& Reports() const { return reports_; }
    void Clear() { reports_.clear(); }

private:
    friend bool detail::CaptureReport(const char*, const std::vector<const char*>&, const std::vector<const char*>&);
    E9ErrorCapture* previous_;
    std::vector<ErrorReport> reports_;
};
} // namespace e9::test
#endif // OPS_NN_TESTS_UT_COMMON_E9_ERROR_CAPTURE_H
