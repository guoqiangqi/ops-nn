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
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace std;
using namespace op;

namespace {
constexpr size_t kPathBufferSize = 4096;
constexpr size_t kCsvColumnCount = 22;

string GetExeDirPath()
{
#if defined(_WIN32)
    char path[MAX_PATH] = {0};
    DWORD len = GetModuleFileNameA(nullptr, path, MAX_PATH);
    string exePath(path, len);
    auto pos = exePath.find_last_of("\\/");
    return pos == string::npos ? string(".\\") : exePath.substr(0, pos + 1);
#else
    char path[kPathBufferSize] = {0};
    ssize_t len = readlink("/proc/self/exe", path, sizeof(path) - 1);
    if (len <= 0) {
        return "./";
    }
    path[len] = '\0';
    string exePath(path);
    auto pos = exePath.find_last_of('/');
    return pos == string::npos ? string("./") : exePath.substr(0, pos + 1);
#endif
}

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
    candidates.emplace_back(JoinPath(GetExeDirPath(), csvName));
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

void SplitStr2Vec(const string &input, const string &delimiter, vector<string> &output)
{
    const auto delimiterLen = delimiter.size();
    string::size_type currPos = 0;
    string::size_type nextPos = input.find(delimiter, currPos);
    while (nextPos != string::npos) {
        output.emplace_back(input.substr(currPos, nextPos - currPos));
        currPos = nextPos + delimiterLen;
        nextPos = input.find(delimiter, currPos);
    }
    if (currPos <= input.size()) {
        output.emplace_back(input.substr(currPos));
    }
}

string Trim(string value)
{
    auto isNotSpace = [](unsigned char c) { return !std::isspace(c); };
    value.erase(value.begin(), std::find_if(value.begin(), value.end(), isNotSpace));
    value.erase(std::find_if(value.rbegin(), value.rend(), isNotSpace).base(), value.end());
    return value;
}

bool ParseBool(const string &value)
{
    string lower = Trim(value);
    transform(lower.begin(), lower.end(), lower.begin(),
              [](unsigned char c) { return static_cast<char>(tolower(c)); });
    return lower == "true" || lower == "1" || lower == "yes";
}

vector<int64_t> ParseDims(const string &value)
{
    const string trimmed = Trim(value);
    if (trimmed.empty() || trimmed == "NONE") {
        return {};
    }
    vector<string> tokens;
    SplitStr2Vec(trimmed, ":", tokens);
    vector<int64_t> dims;
    for (const auto &token : tokens) {
        dims.emplace_back(stoll(Trim(token)));
    }
    return dims;
}

aclDataType ParseDtype(const string &dtype)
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
    auto it = dtypeMap.find(Trim(dtype));
    return it == dtypeMap.end() ? ACL_DT_UNDEFINED : it->second;
}

aclFormat ParseFormat(const string &format)
{
    static const map<string, aclFormat> formatMap = {
        {"ND", ACL_FORMAT_ND},
        {"FRACTAL_NZ", ACL_FORMAT_FRACTAL_NZ},
    };
    auto it = formatMap.find(Trim(format));
    return it == formatMap.end() ? ACL_FORMAT_ND : it->second;
}

aclnnStatus ParseStatus(const string &status)
{
    static const map<string, aclnnStatus> statusMap = {
        {"SUCCESS", ACLNN_SUCCESS},
        {"ERR_PARAM_INVALID", ACLNN_ERR_PARAM_INVALID},
        {"ERR_PARAM_NULLPTR", ACLNN_ERR_PARAM_NULLPTR},
    };
    auto it = statusMap.find(Trim(status));
    return it == statusMap.end() ? ACLNN_SUCCESS : it->second;
}

SocVersion ParseSocVersion(const string &socVersion)
{
    static const map<string, SocVersion> socMap = {
        {"Ascend910B", SocVersion::ASCEND910B},
        {"Ascend950", SocVersion::ASCEND950},
    };
    auto it = socMap.find(Trim(socVersion));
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

        TensorDesc x1Desc = MakeTensorDesc(ParseDims(x1Shape), ParseDtype(x1Dtype), ParseFormat(x1Format));
        TensorDesc x2Desc = MakeTensorDesc(ParseDims(x2Shape), ParseDtype(x2Dtype), ParseFormat(x2Format));
        TensorDesc x1ScaleDesc =
            MakeTensorDesc(ParseDims(x1ScaleShape), ParseDtype(x1ScaleDtype), ParseFormat(x1ScaleFormat));
        TensorDesc x2ScaleDesc =
            MakeTensorDesc(ParseDims(x2ScaleShape), ParseDtype(x2ScaleDtype), ParseFormat(x2ScaleFormat));
        TensorDesc yDesc = MakeTensorDesc(ParseDims(yShape), ParseDtype(yDtype), ParseFormat(yFormat));

        auto ut = OP_API_UT(aclnnQuantBatchMatmulInplaceAdd,
                            INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, yDesc, transposeX1, transposeX2,
                                  groupSize),
                            OUTPUT());
        uint64_t workspaceSize = 0;
        aclnnStatus ret = ut.TestGetWorkspaceSize(&workspaceSize);
        EXPECT_EQ(ret, ParseStatus(expectRet)) << "case=" << caseName;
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
        SplitStr2Vec(line, ",", cols);
        if (cols.empty() || cols[0] == "caseName") {
            continue;
        }
        if (cols.size() != kCsvColumnCount) {
            ADD_FAILURE() << "Bad csv row column count in " << csvPath << ": " << line;
            continue;
        }

        QuantBatchMatmulInplaceAddApiCase testCase;
        size_t idx = 0;
        testCase.caseName = Trim(cols[idx++]);
        testCase.enable = ParseBool(cols[idx++]);
        if (!testCase.enable) {
            continue;
        }
        testCase.socVersion = Trim(cols[idx++]);
        testCase.x1Shape = Trim(cols[idx++]);
        testCase.x1Dtype = Trim(cols[idx++]);
        testCase.x1Format = Trim(cols[idx++]);
        testCase.x2Shape = Trim(cols[idx++]);
        testCase.x2Dtype = Trim(cols[idx++]);
        testCase.x2Format = Trim(cols[idx++]);
        testCase.x1ScaleShape = Trim(cols[idx++]);
        testCase.x1ScaleDtype = Trim(cols[idx++]);
        testCase.x1ScaleFormat = Trim(cols[idx++]);
        testCase.x2ScaleShape = Trim(cols[idx++]);
        testCase.x2ScaleDtype = Trim(cols[idx++]);
        testCase.x2ScaleFormat = Trim(cols[idx++]);
        testCase.yShape = Trim(cols[idx++]);
        testCase.yDtype = Trim(cols[idx++]);
        testCase.yFormat = Trim(cols[idx++]);
        testCase.transposeX1 = ParseBool(cols[idx++]);
        testCase.transposeX2 = ParseBool(cols[idx++]);
        testCase.groupSize = stoll(Trim(cols[idx++]));
        testCase.expectRet = Trim(cols[idx++]);
        cases.emplace_back(testCase);
    }

    EXPECT_FALSE(cases.empty()) << "No valid cases parsed from CSV: " << csvPath;
    return cases;
}

string BuildCaseName(const testing::TestParamInfo<QuantBatchMatmulInplaceAddApiCase> &info)
{
    string name = info.param.caseName;
    for (char &c : name) {
        if (!isalnum(static_cast<unsigned char>(c)) && c != '_') {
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
