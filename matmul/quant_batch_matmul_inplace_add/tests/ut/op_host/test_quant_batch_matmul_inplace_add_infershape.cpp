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
 * \file test_quant_batch_matmul_inplace_add_infershape.cpp
 * \brief CSV-driven unit tests for quant_batch_matmul_inplace_add infershape.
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

#include "infershape_case_executor.h"
#include "infershape_context_faker.h"

using namespace std;

namespace {
constexpr size_t kPathBufferSize = 4096;
constexpr size_t kCsvColumnCount = 17;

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
        JoinPath(cwd, "../../../../../matmul/quant_batch_matmul_inplace_add/tests/ut/op_host/" + csvName));
    if (!codePath.empty()) {
        candidates.emplace_back(
            JoinPath(codePath, "matmul/quant_batch_matmul_inplace_add/tests/ut/op_host/" + csvName));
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

gert::Shape BuildShape(const vector<int64_t> &dims)
{
    gert::Shape shape;
    shape.SetDimNum(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        shape.SetDim(i, dims[i]);
    }
    return shape;
}

gert::StorageShape MakeStorageShape(const vector<int64_t> &dims)
{
    gert::StorageShape shape;
    shape.MutableOriginShape() = BuildShape(dims);
    shape.MutableStorageShape() = BuildShape(dims);
    return shape;
}

ge::DataType ParseDtype(const string &dtype)
{
    static const map<string, ge::DataType> dtypeMap = {
        {"FLOAT", ge::DT_FLOAT},
        {"BF16", ge::DT_BF16},
        {"INT8", ge::DT_INT8},
        {"INT4", ge::DT_INT4},
        {"FLOAT8_E4M3FN", ge::DT_FLOAT8_E4M3FN},
        {"FLOAT8_E5M2", ge::DT_FLOAT8_E5M2},
        {"FLOAT8_E8M0", ge::DT_FLOAT8_E8M0},
        {"HIFLOAT8", ge::DT_HIFLOAT8},
        {"UNDEFINED", ge::DT_UNDEFINED},
    };
    auto it = dtypeMap.find(Trim(dtype));
    return it == dtypeMap.end() ? ge::DT_UNDEFINED : it->second;
}

struct QuantBatchMatmulInplaceAddInfershapeCase {
    void Run() const
    {
        gert::InfershapeContextPara infershapeContextPara(
            "QuantBatchMatmulInplaceAdd",
            {
                {MakeStorageShape(ParseDims(x1Shape)), ParseDtype(x1Dtype), ge::FORMAT_ND},
                {MakeStorageShape(ParseDims(x2Shape)), ParseDtype(x2Dtype), ge::FORMAT_ND},
                {MakeStorageShape(ParseDims(x2ScaleShape)), ParseDtype(x2ScaleDtype), ge::FORMAT_ND},
                {MakeStorageShape(ParseDims(yShape)), ParseDtype(yDtype), ge::FORMAT_ND},
                {MakeStorageShape(ParseDims(x1ScaleShape)), ParseDtype(x1ScaleDtype), ge::FORMAT_ND},
            },
            {
                {MakeStorageShape(ParseDims("NONE")), ge::DT_FLOAT, ge::FORMAT_ND},
            },
            {
                {"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(transposeX1)},
                {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(transposeX2)},
                {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(groupSize)},
            });

        vector<vector<int64_t>> expectShape = {ParseDims(expectOutputShape)};
        ExecuteTestCase(infershapeContextPara, expectSuccess ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED, expectShape);
    }

    string caseName;
    bool enable = true;
    bool expectSuccess = false;
    string expectOutputShape;
    string x1Shape;
    string x2Shape;
    string x2ScaleShape;
    string yShape;
    string x1ScaleShape;
    string x1Dtype;
    string x2Dtype;
    string x2ScaleDtype;
    string yDtype;
    string x1ScaleDtype;
    bool transposeX1 = false;
    bool transposeX2 = false;
    int64_t groupSize = 0;
};

vector<QuantBatchMatmulInplaceAddInfershapeCase> LoadCases()
{
    vector<QuantBatchMatmulInplaceAddInfershapeCase> cases;
    const string csvPath = ResolveCsvPath("test_quant_batch_matmul_inplace_add_infershape.csv");
    ifstream csvData(csvPath, ios::in);
    EXPECT_TRUE(csvData.is_open()) << "cannot open case file " << csvPath;
    if (!csvData.is_open()) {
        return cases;
    }

    string line;
    while (getline(csvData, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }

        vector<string> items;
        SplitStr2Vec(line, ",", items);
        if (items.empty() || items[0] == "caseName") {
            continue;
        }
        if (items.size() != kCsvColumnCount) {
            ADD_FAILURE() << "Bad csv row column count in " << csvPath << ": " << line;
            continue;
        }

        size_t idx = 0;
        QuantBatchMatmulInplaceAddInfershapeCase tc;
        tc.caseName = Trim(items[idx++]);
        tc.enable = ParseBool(items[idx++]);
        if (!tc.enable) {
            continue;
        }
        tc.expectSuccess = ParseBool(items[idx++]);
        tc.expectOutputShape = Trim(items[idx++]);
        tc.x1Shape = Trim(items[idx++]);
        tc.x2Shape = Trim(items[idx++]);
        tc.x2ScaleShape = Trim(items[idx++]);
        tc.yShape = Trim(items[idx++]);
        tc.x1ScaleShape = Trim(items[idx++]);
        tc.x1Dtype = Trim(items[idx++]);
        tc.x2Dtype = Trim(items[idx++]);
        tc.x2ScaleDtype = Trim(items[idx++]);
        tc.yDtype = Trim(items[idx++]);
        tc.x1ScaleDtype = Trim(items[idx++]);
        tc.transposeX1 = ParseBool(items[idx++]);
        tc.transposeX2 = ParseBool(items[idx++]);
        tc.groupSize = stoll(Trim(items[idx++]));
        cases.emplace_back(tc);
    }

    EXPECT_FALSE(cases.empty()) << "No valid cases parsed from CSV: " << csvPath;
    return cases;
}

string MakeParamName(const testing::TestParamInfo<QuantBatchMatmulInplaceAddInfershapeCase> &info)
{
    string name = info.param.caseName;
    transform(name.begin(), name.end(), name.begin(),
              [](unsigned char c) { return isalnum(c) ? static_cast<char>(c) : '_'; });
    return name;
}
} // namespace

namespace QuantBatchMatmulInplaceAddInferShapeUT {
class TestQuantBatchMatmulInplaceAddInferShape
    : public testing::TestWithParam<QuantBatchMatmulInplaceAddInfershapeCase> {};

TEST_P(TestQuantBatchMatmulInplaceAddInferShape, csvDrivenCase)
{
    GetParam().Run();
}

INSTANTIATE_TEST_SUITE_P(QBMMIA_INFERSHAPE_CSV, TestQuantBatchMatmulInplaceAddInferShape,
                         testing::ValuesIn(LoadCases()), MakeParamName);
} // namespace QuantBatchMatmulInplaceAddInferShapeUT
