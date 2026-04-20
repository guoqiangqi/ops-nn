/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef NN_TESTS_UT_COMMON_CSV_TEST_UTILS_H_
#define NN_TESTS_UT_COMMON_CSV_TEST_UTILS_H_

#include <cstddef>
#include <string>
#include <vector>

namespace ut_csv {

inline std::string Trim(const std::string &input)
{
    const auto beginPos = input.find_first_not_of(" \t\r\n");
    if (beginPos == std::string::npos) {
        return "";
    }
    const auto endPos = input.find_last_not_of(" \t\r\n");
    return input.substr(beginPos, endPos - beginPos + 1);
}

inline void SplitStr2Vec(const std::string &input, const std::string &delimiter, std::vector<std::string> &output)
{
    output.clear();
    const auto delimiterLen = delimiter.size();
    std::string::size_type currPos = 0;
    std::string::size_type nextPos = input.find(delimiter, currPos);
    while (nextPos != std::string::npos) {
        output.emplace_back(input.substr(currPos, nextPos - currPos));
        currPos = nextPos + delimiterLen;
        nextPos = input.find(delimiter, currPos);
    }
    if (currPos <= input.size()) {
        output.emplace_back(input.substr(currPos));
    }
}

inline std::vector<int64_t> ParseInt64Vec(const std::string &value)
{
    std::vector<int64_t> result;
    const std::string trimmed = Trim(value);
    if (trimmed.empty()) {
        return result;
    }
    std::vector<std::string> items;
    SplitStr2Vec(trimmed, " ", items);
    for (const auto &item : items) {
        const std::string token = Trim(item);
        if (!token.empty()) {
            result.push_back(static_cast<int64_t>(std::stoll(token)));
        }
    }
    return result;
}

inline bool ParseBool(const std::string &value)
{
    const std::string trimmed = Trim(value);
    return trimmed == "true" || trimmed == "1" || trimmed == "TRUE";
}

inline int ParseIntOrDefault(const std::string &value, int defaultValue)
{
    const std::string trimmed = Trim(value);
    if (trimmed.empty()) {
        return defaultValue;
    }
    return std::stoi(trimmed);
}

inline std::vector<int64_t> MakeDefaultStride(const std::vector<int64_t> &shape)
{
    std::vector<int64_t> stride(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        stride[static_cast<size_t>(i)] =
            stride[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
    }
    return stride;
}

inline std::string UtCsvRepoRootFromExeDir(const std::string &exeDir)
{
    return exeDir + "../../../../";
}

inline std::string UtCsvPathUnderRepoRoot(const std::string &exeDir, const std::string &relativePath)
{
    return UtCsvRepoRootFromExeDir(exeDir) + relativePath;
}

} // namespace ut_csv

#endif // NN_TESTS_UT_COMMON_CSV_TEST_UTILS_H_
