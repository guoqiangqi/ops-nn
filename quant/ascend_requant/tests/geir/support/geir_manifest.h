/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCEND_REQUANT_GEIR_MANIFEST_H
#define ASCEND_REQUANT_GEIR_MANIFEST_H

#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "support/geir_common.h"

namespace geir_test {

struct ManifestCase {
    std::string id;
    std::string category;
    std::string mode;
    std::string capabilities;
    DType input0_dtype = DType::kF32;
    DType input1_dtype = DType::kF32;
    std::vector<int64_t> input0_shape;
    std::vector<int64_t> input1_shape;
    bool expect_reject = false;
    std::vector<int64_t> expected_shape;
    DType expected_dtype = DType::kF32;
    std::string group;
    std::map<std::string, std::string> fields;
};

inline std::vector<std::string> Split(const std::string &text, char separator)
{
    std::vector<std::string> fields;
    std::stringstream stream(text);
    std::string field;
    while (std::getline(stream, field, separator)) {
        fields.push_back(field);
    }
    if (!text.empty() && text.back() == separator) {
        fields.emplace_back();
    }
    return fields;
}

inline bool ParseShape(const std::string &text, std::vector<int64_t> &shape)
{
    shape.clear();
    if (text == "-") {
        return true;
    }
    if (text.size() < 2U || text.front() != '[' || text.back() != ']') {
        return false;
    }
    const std::string body = text.substr(1U, text.size() - 2U);
    if (body.empty()) {
        return true;
    }
    for (const std::string &part : Split(body, ',')) {
        try {
            size_t used = 0U;
            const int64_t value = std::stoll(part, &used);
            if (used != part.size()) {
                return false;
            }
            shape.push_back(value);
        } catch (...) {
            return false;
        }
    }
    return true;
}

inline bool HasCapability(const ManifestCase &test_case,
                          const std::string &capability)
{
    for (const std::string &item : Split(test_case.capabilities, ',')) {
        if (item == capability) {
            return true;
        }
    }
    return false;
}

inline bool LoadManifest(const std::string &path,
                         std::vector<ManifestCase> &cases)
{
    std::ifstream input(path);
    if (!input) {
        std::fprintf(stderr, "cannot open manifest: %s\n", path.c_str());
        return false;
    }
    const std::vector<std::string> base_header = {
        "id", "category", "mode", "capabilities",
        "input0_dtype", "input1_dtype", "input0_shape", "input1_shape",
        "expect", "expected_shape", "expected_dtype", "group",
    };
    std::string line;
    if (!std::getline(input, line)) {
        std::fprintf(stderr, "invalid cases.tsv header\n");
        return false;
    }
    const std::vector<std::string> header = Split(line, '\t');
    bool valid_header = header.size() >= base_header.size();
    for (size_t i = 0; valid_header && i < base_header.size(); ++i) {
        valid_header = header[i] == base_header[i];
    }
    std::set<std::string> header_names;
    for (size_t i = 0; i < header.size(); ++i) {
        valid_header = valid_header && !header[i].empty() &&
            header_names.insert(header[i]).second;
    }
    if (!valid_header) {
        std::fprintf(stderr, "invalid cases.tsv header\n");
        return false;
    }

    std::set<std::string> ids;
    size_t line_number = 1U;
    while (std::getline(input, line)) {
        ++line_number;
        if (line.empty()) {
            continue;
        }
        const std::vector<std::string> values = Split(line, '\t');
        if (values.size() != header.size()) {
            std::fprintf(stderr, "invalid cases.tsv row %zu\n", line_number);
            return false;
        }
        ManifestCase test_case;
        for (size_t i = 0; i < header.size(); ++i) {
            test_case.fields.emplace(header[i], values[i]);
        }
        test_case.id = values[0];
        test_case.category = values[1];
        test_case.mode = values[2];
        test_case.capabilities = values[3];
        test_case.expect_reject = values[8] == "reject";
        test_case.group = values[11];
        if (test_case.id.empty() || !ids.insert(test_case.id).second ||
            !ParseDType(values[4], test_case.input0_dtype) ||
            !ParseDType(values[5], test_case.input1_dtype) ||
            !ParseShape(values[6], test_case.input0_shape) ||
            !ParseShape(values[7], test_case.input1_shape) ||
            (values[8] != "accept" && values[8] != "reject") ||
            !ParseShape(values[9], test_case.expected_shape)) {
            std::fprintf(stderr, "invalid cases.tsv row %zu\n", line_number);
            return false;
        }
        if (values[10] != "-" &&
            !ParseDType(values[10],
                        test_case.expected_dtype)) {
            std::fprintf(stderr, "invalid output dtype at row %zu\n",
                         line_number);
            return false;
        }
        if (test_case.mode != "static" && test_case.mode != "dynamic" &&
            test_case.mode != "reject" &&
            test_case.mode != "dtype-callback") {
            std::fprintf(stderr, "invalid mode at row %zu\n", line_number);
            return false;
        }
        if (test_case.mode == "dynamic" &&
            (test_case.group.empty() || test_case.group == "-")) {
            std::fprintf(stderr, "dynamic row %zu requires a group\n",
                         line_number);
            return false;
        }
        cases.push_back(std::move(test_case));
    }
    return !cases.empty();
}

}  // namespace geir_test

#endif
