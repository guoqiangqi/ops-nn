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
 * \file test_quant_batch_matmul_inplace_add_tiling.cpp
 * \brief CSV-driven unit tests for quant_batch_matmul_inplace_add tiling.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <type_traits>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <unistd.h>
#endif

#include "../../../op_host/op_tiling/quant_batch_matmul_inplace_add_tiling.h"
#include "../../../../quant_batch_matmul_v3/op_host/op_tiling/quant_batch_matmul_v3_compile_info.h"
#include "tiling_case_executor.h"
#include "tiling_context_faker.h"

using namespace std;

namespace {
constexpr size_t kPathBufferSize = 4096;
constexpr size_t kCsvColumnCount = 36;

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

uint64_t ParseU64(const string &value)
{
    const string trimmed = Trim(value);
    return trimmed.empty() ? 0UL : static_cast<uint64_t>(stoull(trimmed));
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

ge::Format ParseFormat(const string &format)
{
    static const map<string, ge::Format> formatMap = {
        {"ND", ge::FORMAT_ND},
        {"FRACTAL_NZ", ge::FORMAT_FRACTAL_NZ},
        {"NONE", ge::FORMAT_ND},
    };
    auto it = formatMap.find(Trim(format));
    return it == formatMap.end() ? ge::FORMAT_ND : it->second;
}

ge::graphStatus ParseGraphStatus(const string &status)
{
    return Trim(status) == "SUCCESS" ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
}

template<typename...>
using VoidT = void;

template<typename T, typename = VoidT<>>
struct HasAscend950 : std::false_type {};

template<typename T>
struct HasAscend950<T, VoidT<decltype(T::ASCEND950)>> : std::true_type {};

template<typename T, bool Has950 = HasAscend950<T>::value>
struct Soc950Resolver {
    static T Resolve()
    {
        return T::RESERVED_VERSION;
    }
};

template<typename T>
struct Soc950Resolver<T, true> {
    static T Resolve()
    {
        return T::ASCEND950;
    }
};

platform_ascendc::SocVersion ParseSocVersion(const string &socVersion)
{
    const platform_ascendc::SocVersion soc950 = Soc950Resolver<platform_ascendc::SocVersion>::Resolve();
    static const map<string, platform_ascendc::SocVersion> socMap = {
        {"Ascend910B", platform_ascendc::SocVersion::ASCEND910B},
        {"Ascend950", soc950},
    };
    auto it = socMap.find(Trim(socVersion));
    return it == socMap.end() ? soc950 : it->second;
}

struct QuantBatchMatmulInplaceAddTilingCase {
    void Run() const
    {
        optiling::QuantBatchMatmulV3CompileInfo compileInfo;
        compileInfo.ubSize = ParseU64(ubSize);
        compileInfo.l1Size = ParseU64(l1Size);
        compileInfo.l2Size = ParseU64(l2Size);
        compileInfo.l0cSize = ParseU64(l0CSize);
        compileInfo.l0aSize = ParseU64(l0ASize);
        compileInfo.l0bSize = ParseU64(l0BSize);
        compileInfo.workspaceNum = static_cast<uint32_t>(ParseU64(workspaceNum));
        compileInfo.aivNum = static_cast<uint32_t>(ParseU64(aivNum));
        compileInfo.aicNum = static_cast<uint32_t>(ParseU64(aicNum));
        compileInfo.supportL0c2Out = ParseBool(supportL0c2Out);
        compileInfo.supportL12BtBf16 = ParseBool(supportL12BtBf16);
        compileInfo.supportMmadS8S4 = ParseBool(supportMmadS8S4);
        compileInfo.socVersion = ParseSocVersion(socVersion);
        compileInfo.socVersionStr = Trim(socVersion);

        gert::TilingContextPara tilingContextPara(
            "QuantBatchMatmulInplaceAdd",
            {
                {MakeStorageShape(ParseDims(x1Shape)), ParseDtype(x1Dtype), ParseFormat(x1Format)},
                {MakeStorageShape(ParseDims(x2Shape)), ParseDtype(x2Dtype), ParseFormat(x2Format)},
                {MakeStorageShape(ParseDims(x2ScaleShape)), ParseDtype(x2ScaleDtype), ParseFormat(x2ScaleFormat)},
                {MakeStorageShape(ParseDims(yShape)), ParseDtype(yDtype), ParseFormat(yFormat)},
                {MakeStorageShape(ParseDims(x1ScaleShape)), ParseDtype(x1ScaleDtype), ParseFormat(x1ScaleFormat)},
            },
            {
                {MakeStorageShape(ParseDims(yShape)), ParseDtype(yDtype), ParseFormat(yFormat)},
            },
            {
                {"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(transposeX1)},
                {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(transposeX2)},
                {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(groupSize)},
            },
            &compileInfo,
            Trim(socVersion),
            ParseU64(aicNum),
            ParseU64(ubSize));

        const ge::graphStatus expectStatus = ParseGraphStatus(expectResult);
        if (expectStatus == ge::GRAPH_SUCCESS) {
            TilingInfo tilingInfo;
            bool tilingResult = ExecuteTiling(tilingContextPara, tilingInfo);
            ASSERT_TRUE(tilingResult) << "case=" << caseName;
            EXPECT_EQ(tilingInfo.tilingKey, static_cast<int64_t>(ParseU64(expectTilingKey))) << "case=" << caseName;
            EXPECT_EQ(tilingInfo.blockNum, ParseU64(expectBlockDim)) << "case=" << caseName;
            return;
        }

        ExecuteTestCase(tilingContextPara, expectStatus);
    }

    string caseName;
    bool enable = true;
    string socVersion;
    string aicNum;
    string aivNum;
    string ubSize;
    string l1Size;
    string l2Size;
    string l0CSize;
    string l0ASize;
    string l0BSize;
    string workspaceNum;
    string supportL0c2Out;
    string supportL12BtBf16;
    string supportMmadS8S4;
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
    string x1Format;
    string x2Format;
    string x2ScaleFormat;
    string yFormat;
    string x1ScaleFormat;
    bool transposeX1 = false;
    bool transposeX2 = false;
    int64_t groupSize = 0;
    string expectResult;
    string expectBlockDim;
    string expectTilingKey;
};

vector<QuantBatchMatmulInplaceAddTilingCase> LoadCases(const string &csvPath)
{
    vector<QuantBatchMatmulInplaceAddTilingCase> cases;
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

        QuantBatchMatmulInplaceAddTilingCase testCase;
        size_t idx = 0;
        testCase.caseName = Trim(items[idx++]);
        testCase.enable = ParseBool(items[idx++]);
        if (!testCase.enable) {
            continue;
        }
        testCase.socVersion = Trim(items[idx++]);
        testCase.aicNum = Trim(items[idx++]);
        testCase.aivNum = Trim(items[idx++]);
        testCase.ubSize = Trim(items[idx++]);
        testCase.l1Size = Trim(items[idx++]);
        testCase.l2Size = Trim(items[idx++]);
        testCase.l0CSize = Trim(items[idx++]);
        testCase.l0ASize = Trim(items[idx++]);
        testCase.l0BSize = Trim(items[idx++]);
        testCase.workspaceNum = Trim(items[idx++]);
        testCase.supportL0c2Out = Trim(items[idx++]);
        testCase.supportL12BtBf16 = Trim(items[idx++]);
        testCase.supportMmadS8S4 = Trim(items[idx++]);
        testCase.x1Shape = Trim(items[idx++]);
        testCase.x2Shape = Trim(items[idx++]);
        testCase.x2ScaleShape = Trim(items[idx++]);
        testCase.yShape = Trim(items[idx++]);
        testCase.x1ScaleShape = Trim(items[idx++]);
        testCase.x1Dtype = Trim(items[idx++]);
        testCase.x2Dtype = Trim(items[idx++]);
        testCase.x2ScaleDtype = Trim(items[idx++]);
        testCase.yDtype = Trim(items[idx++]);
        testCase.x1ScaleDtype = Trim(items[idx++]);
        testCase.x1Format = Trim(items[idx++]);
        testCase.x2Format = Trim(items[idx++]);
        testCase.x2ScaleFormat = Trim(items[idx++]);
        testCase.yFormat = Trim(items[idx++]);
        testCase.x1ScaleFormat = Trim(items[idx++]);
        testCase.transposeX1 = ParseBool(items[idx++]);
        testCase.transposeX2 = ParseBool(items[idx++]);
        testCase.groupSize = stoll(Trim(items[idx++]));
        testCase.expectResult = Trim(items[idx++]);
        testCase.expectBlockDim = Trim(items[idx++]);
        testCase.expectTilingKey = Trim(items[idx++]);
        cases.emplace_back(testCase);
    }

    EXPECT_FALSE(cases.empty()) << "No valid cases parsed from CSV: " << csvPath;
    return cases;
}

string MakeParamName(const testing::TestParamInfo<QuantBatchMatmulInplaceAddTilingCase> &info)
{
    string name = info.param.caseName;
    transform(name.begin(), name.end(), name.begin(),
              [](unsigned char c) { return isalnum(c) ? static_cast<char>(c) : '_'; });
    return name;
}
} // namespace

namespace QuantBatchMatmulInplaceAddTilingUT {
class TestQuantBatchMatmulInplaceAddTiling : public testing::TestWithParam<QuantBatchMatmulInplaceAddTilingCase> {};

TEST_P(TestQuantBatchMatmulInplaceAddTiling, csvDrivenCase)
{
    GetParam().Run();
}

INSTANTIATE_TEST_SUITE_P(
    QBMMIA_TILING_CSV, TestQuantBatchMatmulInplaceAddTiling,
    testing::ValuesIn(LoadCases(ResolveCsvPath("test_quant_batch_matmul_inplace_add_tiling.csv"))), MakeParamName);
} // namespace QuantBatchMatmulInplaceAddTilingUT
