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
 * \file test_aclnn_quant_batch_matmul_inplace_add.cpp
 * \brief CSV-driven unit tests for aclnnQuantBatchMatmulInplaceAdd.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <unistd.h>
#endif

#include "../../../op_api/aclnn_quant_batch_matmul_inplace_add.h"
#include "../../../../../tests/ut/common/ut_string_utils.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace std;
using namespace op;

namespace {
constexpr size_t kPathBufferSize = 4096;
constexpr size_t kCsvColumnCount = 22;

string GetCurrentFileDir()
{
    string filePath = __FILE__;
    auto pos = filePath.find_last_of("\\/");
    return pos == string::npos ? string(".") : filePath.substr(0, pos);
}

string GetCwd()
{
#if defined(_WIN32)
    char path[MAX_PATH] = {0};
    DWORD len = GetCurrentDirectoryA(MAX_PATH, path);
    return len == 0 ? string(".") : string(path, len);
#else
    char path[kPathBufferSize] = {0};
    if (getcwd(path, sizeof(path)) == nullptr) {
        return ".";
    }
    return string(path);
#endif
}

string JoinPath(const string &dir, const string &file)
{
    if (dir.empty()) {
        return file;
    }
    char last = dir.back();
    if (last == '/' || last == '\\') {
        return dir + file;
    }
    return dir + "/" + file;
}

bool FileExists(const string &path)
{
    ifstream in(path);
    return in.is_open();
}

string ResolveCsvPath(const string &csvName)
{
    const string cwd = GetCwd();
    const string codePath = []() {
        const char *env = std::getenv("CODE_PATH");
        return env == nullptr ? string() : string(env);
    }();

    vector<string> candidates;
    candidates.emplace_back(JoinPath(ut_str::GetExeDirPath(), csvName));
    candidates.emplace_back(JoinPath(GetCurrentFileDir(), csvName));
    candidates.emplace_back(JoinPath(cwd, csvName));
    candidates.emplace_back(
        JoinPath(cwd, "../../../../../matmul/quant_batch_matmul_inplace_add/tests/ut/op_api/" + csvName));
    if (!codePath.empty()) {
        candidates.emplace_back(
            JoinPath(codePath, "matmul/quant_batch_matmul_inplace_add/tests/ut/op_api/" + csvName));
    }

    for (const auto &path : candidates) {
        if (FileExists(path)) {
            return path;
        }
    }
    return candidates.front();
}

vector<int64_t> ParseDims(const string &value)
{
    const string trimmed = ut_str::Trim(value);
    if (trimmed.empty() || trimmed == "NONE") {
        return {};
    }
    vector<string> tokens;
    ut_str::SplitStr2Vec(trimmed, ":", tokens);
    vector<int64_t> dims;
    for (const auto &token : tokens) {
        dims.emplace_back(stoll(ut_str::Trim(token)));
    }
    return dims;
}

aclDataType ParseAclDataTypeForQbmmia(const string &dtype)
{
    static const map<string, aclDataType> dtypeMap = {
        {"FLOAT", ACL_FLOAT},
        {"BF16", ACL_BF16},
        {"INT8", ACL_INT8},
        {"INT4", ACL_INT4},
        {"FLOAT8_E4M3FN", ACL_FLOAT8_E4M3FN},
        {"FLOAT8_E5M2", ACL_FLOAT8_E5M2},
        {"FLOAT8_E8M0", ACL_FLOAT8_E8M0},
        {"HIFLOAT8", ACL_HIFLOAT8},
        {"UNDEFINED", ACL_DT_UNDEFINED},
    };
    auto it = dtypeMap.find(ut_str::Trim(dtype));
    return it == dtypeMap.end() ? ACL_DT_UNDEFINED : it->second;
}

aclFormat ParseAclFormatForQbmmia(const string &format)
{
    static const map<string, aclFormat> formatMap = {
        {"ND", ACL_FORMAT_ND},
        {"FRACTAL_NZ", ACL_FORMAT_FRACTAL_NZ},
    };
    auto it = formatMap.find(ut_str::Trim(format));
    return it == formatMap.end() ? ACL_FORMAT_ND : it->second;
}

aclnnStatus ParseAclnnStatusForQbmmia(const string &status)
{
    static const map<string, aclnnStatus> statusMap = {
        {"SUCCESS", ACLNN_SUCCESS},
        {"ERR_PARAM_INVALID", ACLNN_ERR_PARAM_INVALID},
        {"ERR_PARAM_NULLPTR", ACLNN_ERR_PARAM_NULLPTR},
    };
    auto it = statusMap.find(ut_str::Trim(status));
    return it == statusMap.end() ? ACLNN_SUCCESS : it->second;
}

SocVersion ParseSocVersion(const string &socVersion)
{
    static const map<string, SocVersion> socMap = {
        {"Ascend910B", SocVersion::ASCEND910B},
        {"Ascend950", SocVersion::ASCEND950},
    };
    auto it = socMap.find(ut_str::Trim(socVersion));
    return it == socMap.end() ? SocVersion::ASCEND950 : it->second;
}

TensorDesc MakeTensorDesc(const vector<int64_t> &shape, aclDataType dtype, aclFormat format)
{
    return TensorDesc(shape, dtype, format).ValueRange(-1, 1);
}

struct QuantBatchMatmulInplaceAddApiCase {
    void Run() const
    {
        SocVersionManager versionManager(ParseSocVersion(socVersion));

        TensorDesc x1Desc = MakeTensorDesc(ParseDims(x1Shape), ParseAclDataTypeForQbmmia(x1Dtype),
                                           ParseAclFormatForQbmmia(x1Format));
        TensorDesc x2Desc = MakeTensorDesc(ParseDims(x2Shape), ParseAclDataTypeForQbmmia(x2Dtype),
                                           ParseAclFormatForQbmmia(x2Format));
        TensorDesc x1ScaleDesc =
            MakeTensorDesc(ParseDims(x1ScaleShape), ParseAclDataTypeForQbmmia(x1ScaleDtype),
                           ParseAclFormatForQbmmia(x1ScaleFormat));
        TensorDesc x2ScaleDesc =
            MakeTensorDesc(ParseDims(x2ScaleShape), ParseAclDataTypeForQbmmia(x2ScaleDtype),
                           ParseAclFormatForQbmmia(x2ScaleFormat));
        TensorDesc yDesc =
            MakeTensorDesc(ParseDims(yShape), ParseAclDataTypeForQbmmia(yDtype), ParseAclFormatForQbmmia(yFormat));

        auto ut = OP_API_UT(aclnnQuantBatchMatmulInplaceAdd,
                            INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, yDesc, transposeX1, transposeX2,
                                  groupSize),
                            OUTPUT());
        uint64_t workspaceSize = 0;
        aclnnStatus ret = ut.TestGetWorkspaceSize(&workspaceSize);
        EXPECT_EQ(ret, ParseAclnnStatusForQbmmia(expectRet)) << "case=" << caseName;
    }

    string caseName;
    bool enable = true;
    string socVersion;
    string x1Shape;
    string x1Dtype;
    string x1Format;
    string x2Shape;
    string x2Dtype;
    string x2Format;
    string x1ScaleShape;
    string x1ScaleDtype;
    string x1ScaleFormat;
    string x2ScaleShape;
    string x2ScaleDtype;
    string x2ScaleFormat;
    string yShape;
    string yDtype;
    string yFormat;
    bool transposeX1 = false;
    bool transposeX2 = false;
    int64_t groupSize = 0;
    string expectRet;
};

vector<QuantBatchMatmulInplaceAddApiCase> LoadCases(const string &csvPath)
{
    ifstream in(csvPath);
    EXPECT_TRUE(in.is_open()) << "Failed to open CSV file: " << csvPath;
    vector<QuantBatchMatmulInplaceAddApiCase> cases;
    string line;
    while (getline(in, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }

        vector<string> cols;
        ut_str::SplitStr2Vec(line, ",", cols);
        if (cols.empty() || cols[0] == "caseName") {
            continue;
        }
        if (cols.size() != kCsvColumnCount) {
            ADD_FAILURE() << "Bad csv row column count in " << csvPath << ": " << line;
            continue;
        }

        QuantBatchMatmulInplaceAddApiCase testCase;
        size_t idx = 0;
        testCase.caseName = ut_str::Trim(cols[idx++]);
        testCase.enable = ut_str::ParseBool(cols[idx++]);
        if (!testCase.enable) {
            continue;
        }
        testCase.socVersion = ut_str::Trim(cols[idx++]);
        testCase.x1Shape = ut_str::Trim(cols[idx++]);
        testCase.x1Dtype = ut_str::Trim(cols[idx++]);
        testCase.x1Format = ut_str::Trim(cols[idx++]);
        testCase.x2Shape = ut_str::Trim(cols[idx++]);
        testCase.x2Dtype = ut_str::Trim(cols[idx++]);
        testCase.x2Format = ut_str::Trim(cols[idx++]);
        testCase.x1ScaleShape = ut_str::Trim(cols[idx++]);
        testCase.x1ScaleDtype = ut_str::Trim(cols[idx++]);
        testCase.x1ScaleFormat = ut_str::Trim(cols[idx++]);
        testCase.x2ScaleShape = ut_str::Trim(cols[idx++]);
        testCase.x2ScaleDtype = ut_str::Trim(cols[idx++]);
        testCase.x2ScaleFormat = ut_str::Trim(cols[idx++]);
        testCase.yShape = ut_str::Trim(cols[idx++]);
        testCase.yDtype = ut_str::Trim(cols[idx++]);
        testCase.yFormat = ut_str::Trim(cols[idx++]);
        testCase.transposeX1 = ut_str::ParseBool(cols[idx++]);
        testCase.transposeX2 = ut_str::ParseBool(cols[idx++]);
        testCase.groupSize = stoll(ut_str::Trim(cols[idx++]));
        testCase.expectRet = ut_str::Trim(cols[idx++]);
        cases.emplace_back(testCase);
    }

    EXPECT_FALSE(cases.empty()) << "No valid cases parsed from CSV: " << csvPath;
    return cases;
}

string BuildCaseName(const testing::TestParamInfo<QuantBatchMatmulInplaceAddApiCase> &info)
{
    string name = info.param.caseName;
    for (char &c : name) {
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_') {
            c = '_';
        }
    }
    return name;
}

class QuantBatchMatmulInplaceAddApiCsvTest : public testing::TestWithParam<QuantBatchMatmulInplaceAddApiCase> {};

TEST_P(QuantBatchMatmulInplaceAddApiCsvTest, runCase)
{
    GetParam().Run();
}

INSTANTIATE_TEST_SUITE_P(
    QBMMIA_OP_API_CSV, QuantBatchMatmulInplaceAddApiCsvTest,
    testing::ValuesIn(LoadCases(ResolveCsvPath("test_aclnn_quant_batch_matmul_inplace_add.csv"))), BuildCaseName);
} // namespace
