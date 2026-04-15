/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <float.h>
#include <thread>
#include <gmock/gmock.h>
#include <vector>
#include <array>
#include <fstream>
#include <map>
#include <sstream>
#include <limits.h>
#include <unistd.h>
#include "gtest/gtest.h"

#include "../../../op_api/aclnn_quant_matmul_v4.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

using namespace std;
using namespace op;

static std::string GetExeDirPath()
{
    std::string exePath("./");
    char path[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", path, sizeof(path));
    if (n > 0) {
        path[n] = '\0';
        exePath.assign(path);
        auto pos = exePath.find_last_of('/');
        if (pos != std::string::npos) {
            exePath.erase(pos + 1);
        } else {
            exePath.assign("./");
        }
    }
    return exePath;
}

static string Trim(const string &input)
{
    const auto first = input.find_first_not_of(" \t\r\n");
    if (first == string::npos) {
        return "";
    }
    const auto last = input.find_last_not_of(" \t\r\n");
    return input.substr(first, last - first + 1);
}

static void SplitStr2Vec(const string &input, const string &delimiter, vector<string> &output)
{
    output.clear();
    auto delimiterLen = delimiter.size();
    std::string::size_type currPos = 0;
    std::string::size_type nextPos = input.find(delimiter, currPos);
    while (nextPos != std::string::npos) {
        output.emplace_back(input.substr(currPos, nextPos - currPos));
        currPos = nextPos + delimiterLen;
        nextPos = input.find(delimiter, currPos);
    }
    output.emplace_back(input.substr(currPos));
}

static vector<int64_t> ParseInt64Vector(const string &value)
{
    vector<int64_t> result;
    std::istringstream stream(Trim(value));
    int64_t dim = 0;
    while (stream >> dim) {
        result.push_back(dim);
    }
    return result;
}

static aclDataType ParseAclDataType(const string &value)
{
    static const map<string, aclDataType> kDtypeMap = {
        {"ACL_INT4", ACL_INT4},
        {"ACL_INT8", ACL_INT8},
        {"ACL_INT64", ACL_INT64},
        {"ACL_INT32", ACL_INT32},
        {"ACL_UINT64", ACL_UINT64},
        {"ACL_FLOAT", ACL_FLOAT},
        {"ACL_FLOAT16", ACL_FLOAT16},
        {"ACL_BF16", ACL_BF16},
    };
    const string key = Trim(value);
    const auto it = kDtypeMap.find(key);
    if (it != kDtypeMap.end()) {
        return it->second;
    }
    return ACL_FLOAT16;
}

static aclnnStatus ParseAclnnStatus(const string &value)
{
    static const map<string, aclnnStatus> kStatusMap = {
        {"ACLNN_SUCCESS", ACLNN_SUCCESS},
        {"ACLNN_ERR_PARAM_INVALID", ACLNN_ERR_PARAM_INVALID},
        {"ACLNN_ERR_PARAM_NULLPTR", ACLNN_ERR_PARAM_NULLPTR},
    };
    const string key = Trim(value);
    const auto it = kStatusMap.find(key);
    if (it != kStatusMap.end()) {
        return it->second;
    }
    return ACLNN_ERR_PARAM_INVALID;
}

static aclFormat ParseAclFormat(const string &value)
{
    static const map<string, aclFormat> kFormatMap = {
        {"ACL_FORMAT_ND", ACL_FORMAT_ND},
        {"ACL_FORMAT_NCHW", ACL_FORMAT_NCHW},
        {"ACL_FORMAT_FRACTAL_NZ", ACL_FORMAT_FRACTAL_NZ},
    };
    const string key = Trim(value);
    const auto it = kFormatMap.find(key);
    if (it != kFormatMap.end()) {
        return it->second;
    }
    return ACL_FORMAT_ND;
}

static bool ParseBool(const string &value)
{
    const string key = Trim(value);
    return key == "true" || key == "TRUE" || key == "1";
}

struct QuantBatchMatmulV4TestParam {
    string socVersion;
    string caseName;
    vector<int64_t> x1;
    vector<int64_t> x2;
    vector<int64_t> scale;
    vector<int64_t> offset;
    vector<int64_t> bias;
    vector<int64_t> out;
    vector<int64_t> x1_stride;
    vector<int64_t> x2_stride;
    aclDataType scaleType;
    aclDataType outType;
    // out
    aclnnStatus expect_ret;
};

struct QuantBatchMatmulV4SpecialTestParam {
    string caseName;
    vector<int64_t> x1;
    aclDataType x1Type;
    aclFormat x1Format;
    vector<int64_t> x2;
    aclDataType x2Type;
    aclFormat x2Format;
    vector<int64_t> scale;
    aclDataType scaleType;
    bool offsetNull;
    vector<int64_t> offset;
    aclDataType offsetType;
    aclFormat offsetFormat;
    bool pertokenNull;
    vector<int64_t> pertoken;
    aclDataType pertokenType;
    aclFormat pertokenFormat;
    bool biasNull;
    vector<int64_t> bias;
    aclDataType biasType;
    aclFormat biasFormat;
    vector<int64_t> out;
    aclDataType outType;
    bool transposeX1;
    bool transposeX2;
    aclnnStatus expectRet;
};

struct QuantBatchMatmulV4CsvRow {
    string caseGroup;
    string socVersion;
    string caseName;
    vector<int64_t> x1;
    vector<int64_t> x2;
    vector<int64_t> scale;
    vector<int64_t> offset;
    vector<int64_t> bias;
    vector<int64_t> out;
    vector<int64_t> x1Stride;
    vector<int64_t> x2Stride;
    aclDataType scaleType;
    aclDataType outType;
    aclDataType x1Type;
    aclFormat x1Format;
    aclDataType x2Type;
    aclFormat x2Format;
    bool offsetNull;
    aclDataType offsetType;
    aclFormat offsetFormat;
    bool pertokenNull;
    vector<int64_t> pertoken;
    aclDataType pertokenType;
    aclFormat pertokenFormat;
    bool biasNull;
    aclDataType biasType;
    aclFormat biasFormat;
    bool transposeX1;
    bool transposeX2;
    aclnnStatus expectRet;
};

static vector<QuantBatchMatmulV4CsvRow> GetCsvRows()
{
    vector<QuantBatchMatmulV4CsvRow> rows;
    string rootPath(GetExeDirPath() + "../../../../");
    string casePath(rootPath + "matmul/quant_batch_matmul_v3/tests/ut/op_api/test_aclnn_quant_matmul_v4.csv");
    std::cout << "[CSV_UT][V4] loading cases from: " << casePath << std::endl;
    std::ifstream csvData(casePath, std::ios::in);
    if (!csvData.is_open()) {
        std::cout << "cannot open case file " << casePath << ", maybe not exist" << std::endl;
        return rows;
    }

    string line;
    bool skipHeader = true;
    constexpr size_t kExpectedCols = 30UL;
    while (std::getline(csvData, line)) {
        const string trimLine = Trim(line);
        if (trimLine.empty() || trimLine[0] == '#') {
            continue;
        }
        if (skipHeader) {
            skipHeader = false;
            continue;
        }
        vector<string> cols;
        SplitStr2Vec(line, ",", cols);
        if (cols.size() < kExpectedCols) {
            cols.resize(kExpectedCols);
        }
        size_t idx = 0UL;
        QuantBatchMatmulV4CsvRow row;
        row.caseGroup = Trim(cols[idx++]);
        row.socVersion = Trim(cols[idx++]);
        row.caseName = Trim(cols[idx++]);
        row.x1 = ParseInt64Vector(cols[idx++]);
        row.x2 = ParseInt64Vector(cols[idx++]);
        row.scale = ParseInt64Vector(cols[idx++]);
        row.offset = ParseInt64Vector(cols[idx++]);
        row.bias = ParseInt64Vector(cols[idx++]);
        row.out = ParseInt64Vector(cols[idx++]);
        row.x1Stride = ParseInt64Vector(cols[idx++]);
        row.x2Stride = ParseInt64Vector(cols[idx++]);
        row.scaleType = ParseAclDataType(cols[idx++]);
        row.outType = ParseAclDataType(cols[idx++]);
        row.expectRet = ParseAclnnStatus(cols[idx++]);
        row.x1Type = ParseAclDataType(cols[idx++]);
        row.x1Format = ParseAclFormat(cols[idx++]);
        row.x2Type = ParseAclDataType(cols[idx++]);
        row.x2Format = ParseAclFormat(cols[idx++]);
        row.offsetNull = ParseBool(cols[idx++]);
        row.offsetType = ParseAclDataType(cols[idx++]);
        row.offsetFormat = ParseAclFormat(cols[idx++]);
        row.pertokenNull = ParseBool(cols[idx++]);
        row.pertoken = ParseInt64Vector(cols[idx++]);
        row.pertokenType = ParseAclDataType(cols[idx++]);
        row.pertokenFormat = ParseAclFormat(cols[idx++]);
        row.biasNull = ParseBool(cols[idx++]);
        row.biasType = ParseAclDataType(cols[idx++]);
        row.biasFormat = ParseAclFormat(cols[idx++]);
        row.transposeX1 = ParseBool(cols[idx++]);
        row.transposeX2 = ParseBool(cols[idx++]);
        rows.push_back(row);
    }
    std::cout << "[CSV_UT][V4] loaded total row count: " << rows.size() << std::endl;
    return rows;
}

static vector<QuantBatchMatmulV4TestParam> GetParams(const string &socVersion)
{
    vector<QuantBatchMatmulV4TestParam> params;
    const auto rows = GetCsvRows();
    for (const auto &row : rows) {
        if (row.caseGroup != "general" || row.socVersion != socVersion) {
            continue;
        }
        QuantBatchMatmulV4TestParam param;
        param.socVersion = row.socVersion;
        param.caseName = row.caseName;
        param.x1 = row.x1;
        param.x2 = row.x2;
        param.scale = row.scale;
        param.offset = row.offset;
        param.bias = row.bias;
        param.out = row.out;
        param.x1_stride = row.x1Stride;
        param.x2_stride = row.x2Stride;
        param.scaleType = row.scaleType;
        param.outType = row.outType;
        param.expect_ret = row.expectRet;
        params.push_back(param);
    }
    std::cout << "[CSV_UT][V4][GENERAL] loaded case count: " << params.size()
              << ", socVersion=" << socVersion << std::endl;
    return params;
}

static const vector<QuantBatchMatmulV4TestParam> &GetParams950Cache()
{
    static const vector<QuantBatchMatmulV4TestParam> params = GetParams("Ascend950");
    return params;
}

static vector<QuantBatchMatmulV4SpecialTestParam> GetSpecialParams()
{
    vector<QuantBatchMatmulV4SpecialTestParam> params;
    const auto rows = GetCsvRows();
    for (const auto &row : rows) {
        if (row.caseGroup != "special") {
            continue;
        }
        QuantBatchMatmulV4SpecialTestParam p;
        p.caseName = row.caseName;
        p.x1 = row.x1;
        p.x1Type = row.x1Type;
        p.x1Format = row.x1Format;
        p.x2 = row.x2;
        p.x2Type = row.x2Type;
        p.x2Format = row.x2Format;
        p.scale = row.scale;
        p.scaleType = row.scaleType;
        p.offsetNull = row.offsetNull;
        p.offset = row.offset;
        p.offsetType = row.offsetType;
        p.offsetFormat = row.offsetFormat;
        p.pertokenNull = row.pertokenNull;
        p.pertoken = row.pertoken;
        p.pertokenType = row.pertokenType;
        p.pertokenFormat = row.pertokenFormat;
        p.biasNull = row.biasNull;
        p.bias = row.bias;
        p.biasType = row.biasType;
        p.biasFormat = row.biasFormat;
        p.out = row.out;
        p.outType = row.outType;
        p.transposeX1 = row.transposeX1;
        p.transposeX2 = row.transposeX2;
        p.expectRet = row.expectRet;
        params.push_back(p);
    }
    std::cout << "[CSV_UT][V4][SPECIAL] loaded case count: " << params.size() << std::endl;
    return params;
}

class l2_QuantBatchMatmulV4_test : public testing::TestWithParam<QuantBatchMatmulV4TestParam> {
 protected:
  static void SetUpTestCase() { cout << "l2_QuantBatchMatmulV4_test SetUp" << endl; }

  static void TearDownTestCase() { cout << "l2_QuantBatchMatmulV4_test TearDown" << endl; }
};

class l2_QuantBatchMatmulV4_test_310P : public testing::TestWithParam<QuantBatchMatmulV4TestParam> {
 protected:
  static void SetUpTestCase() { cout << "l2_QuantBatchMatmulV4_test_310P SetUp" << endl; }

  static void TearDownTestCase() { cout << "l2_QuantBatchMatmulV4_test_310P TearDown" << endl; }
};

class l2_QuantBatchMatmulV4_test_950 : public testing::TestWithParam<QuantBatchMatmulV4TestParam> {
  protected:
      static void SetUpTestCase() { cout << "l2_QuantBatchMatmulV4_test_950 SetUp" << endl; }

      static void TearDownTestCase() { cout << "l2_QuantBatchMatmulV4_test_950 TearDown" << endl; }
  };

class l2_QuantBatchMatmulV4_special_test : public testing::TestWithParam<QuantBatchMatmulV4SpecialTestParam> {
 protected:
  static void SetUpTestCase() { cout << "l2_QuantBatchMatmulV4_special_test SetUp" << endl; }
  static void TearDownTestCase() { cout << "l2_QuantBatchMatmulV4_special_test TearDown" << endl; }
};

static void TestOneParamCase(const QuantBatchMatmulV4TestParam &param)
{
  std::cout << "run case " << param.caseName << std::endl;
  TensorDesc x1_desc = TensorDesc(param.x1, ACL_INT8, ACL_FORMAT_ND, param.x1_stride);
  TensorDesc x2_desc = TensorDesc(param.x2, ACL_INT8, ACL_FORMAT_ND, param.x2_stride);
  TensorDesc scale_desc = TensorDesc(param.scale, param.scaleType, ACL_FORMAT_ND);
  TensorDesc offset_desc = TensorDesc(param.offset, ACL_FLOAT, ACL_FORMAT_ND);
  TensorDesc bias_desc = TensorDesc(param.bias, ACL_INT32, ACL_FORMAT_ND);
  TensorDesc out_desc = TensorDesc(param.out, param.outType, ACL_FORMAT_ND);
  bool hasOffset = param.offset.size() == 0 ? false : true;
  bool hasBias = param.bias.size() == 0 ? false : true;
  bool hasPertoken = param.bias.size() == 0 ? false : true;
  auto mandtoryInput = std::make_tuple(x1_desc, x2_desc, scale_desc);
  aclnnStatus aclRet = ACLNN_ERR_PARAM_INVALID;
  uint64_t workspace_size = 0;
  if (hasOffset && hasBias) {
    auto ut = OP_API_UT(aclnnQuantMatmulV4,
                        std::tuple_cat(mandtoryInput, std::make_tuple(offset_desc, nullptr, bias_desc, false, false)),
                        OUTPUT(out_desc));
    aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  } else if (hasOffset) {
    auto ut = OP_API_UT(aclnnQuantMatmulV4,
                        std::tuple_cat(mandtoryInput, std::make_tuple(offset_desc, nullptr, nullptr, false, false)),
                        OUTPUT(out_desc));
    aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  } else if (hasBias) {
    auto ut = OP_API_UT(aclnnQuantMatmulV4,
                        std::tuple_cat(mandtoryInput, std::make_tuple(nullptr, nullptr, bias_desc, false, false)),
                        OUTPUT(out_desc));
    aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  } else {
    auto ut = OP_API_UT(aclnnQuantMatmulV4,
                        std::tuple_cat(mandtoryInput, std::make_tuple(nullptr, nullptr, nullptr, false, false)),
                        OUTPUT(out_desc));
    aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  }
  // EXPECT_EQ(aclRet, param.expect_ret);
  std::cout << "end case " << param.caseName << std::endl;
}

TEST_P(l2_QuantBatchMatmulV4_test, ascend910B2_generalTest)
{
    QuantBatchMatmulV4TestParam param = GetParam();
    TestOneParamCase(param);
}
TEST_P(l2_QuantBatchMatmulV4_test_310P, ascend310P_generalTest)
{
    QuantBatchMatmulV4TestParam param = GetParam();
    TestOneParamCase(param);
}
TEST_P(l2_QuantBatchMatmulV4_test_950, ascend950_generalTest)
{
    QuantBatchMatmulV4TestParam param = GetParam();
    TestOneParamCase(param);
}

TEST_P(l2_QuantBatchMatmulV4_special_test, ascend_special_csv_test)
{
    const auto &param = GetParam();
    TensorDesc x1_desc = TensorDesc(param.x1, param.x1Type, param.x1Format).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc(param.x2, param.x2Type, param.x2Format).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc(param.scale, param.scaleType, ACL_FORMAT_ND).ValueRange(-5, 5);
    TensorDesc offset_desc = TensorDesc(param.offset, param.offsetType, param.offsetFormat).ValueRange(-1, 1);
    TensorDesc pertoken_desc = TensorDesc(param.pertoken, param.pertokenType, param.pertokenFormat).ValueRange(-5, 5);
    TensorDesc bias_desc = TensorDesc(param.bias, param.biasType, param.biasFormat).ValueRange(-1, 1);
    TensorDesc out_desc = TensorDesc(param.out, param.outType, ACL_FORMAT_ND).ValueRange(-1, 1);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ACLNN_ERR_PARAM_INVALID;
    if (param.offsetNull && param.pertokenNull && param.biasNull) {
        auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr, nullptr, nullptr,
                            param.transposeX1, param.transposeX2), OUTPUT(out_desc));
        aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    } else if (param.offsetNull && param.pertokenNull) {
        auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr, nullptr, bias_desc,
                            param.transposeX1, param.transposeX2), OUTPUT(out_desc));
        aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    } else if (param.offsetNull && param.biasNull) {
        auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr, pertoken_desc, nullptr,
                            param.transposeX1, param.transposeX2), OUTPUT(out_desc));
        aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    } else if (param.pertokenNull && param.biasNull) {
        auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, offset_desc, nullptr, nullptr,
                            param.transposeX1, param.transposeX2), OUTPUT(out_desc));
        aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    } else if (param.offsetNull) {
        auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr, pertoken_desc, bias_desc,
                            param.transposeX1, param.transposeX2), OUTPUT(out_desc));
        aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    } else if (param.pertokenNull) {
        auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, offset_desc, nullptr, bias_desc,
                            param.transposeX1, param.transposeX2), OUTPUT(out_desc));
        aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    } else if (param.biasNull) {
        auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, offset_desc, pertoken_desc, nullptr,
                            param.transposeX1, param.transposeX2), OUTPUT(out_desc));
        aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    } else {
        auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, offset_desc, pertoken_desc, bias_desc,
                            param.transposeX1, param.transposeX2), OUTPUT(out_desc));
        aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    }
    EXPECT_EQ(aclRet, param.expectRet);
}

INSTANTIATE_TEST_SUITE_P(QuantBatchMatmulV4, l2_QuantBatchMatmulV4_test, testing::ValuesIn(GetParams("Ascend910B2")));
INSTANTIATE_TEST_SUITE_P(Ascend310P_QuantBatchMatmulV4, l2_QuantBatchMatmulV4_test_310P, testing::ValuesIn(GetParams("Ascend310P3")));
INSTANTIATE_TEST_SUITE_P(Ascend950_QuantBatchMatmulV4, l2_QuantBatchMatmulV4_test_950, testing::ValuesIn(GetParams("Ascend950")));
INSTANTIATE_TEST_SUITE_P(QuantBatchMatmulV4Special, l2_QuantBatchMatmulV4_special_test, testing::ValuesIn(GetSpecialParams()));

static void ThreadFunc(const QuantBatchMatmulV4TestParam *params, size_t testcase_num, size_t thread_idx,
                       size_t thread_num)
{
    for (size_t idx = thread_idx; idx < testcase_num; idx += thread_num) {
        TestOneParamCase(params[idx]);
    }
}

static void TestMultiThread(const QuantBatchMatmulV4TestParam *params, size_t testcase_num, size_t thread_num)
{
    std::thread threads[thread_num];
    for (size_t idx = 0; idx < thread_num; ++idx) {
        threads[idx] = std::thread(ThreadFunc, params, testcase_num, idx, thread_num);
    }

    for (size_t idx = 0; idx < thread_num; ++idx) {
        threads[idx].join();
    }
}

// TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_multi_thread)
// {
//     const auto &params910B2 = GetParams("Ascend910B2");
//     TestMultiThread(params910B2.data(), params910B2.size(), 3);
// }

// TEST_F(l2_QuantBatchMatmulV4_test_310P, ascend310P_multi_thread)
// {
//     const auto &params310P = GetParams("Ascend310P3");
//     TestMultiThread(params310P.data(), params310P.size(), 3);
// }

TEST_F(l2_QuantBatchMatmulV4_test_950, ascend950_multi_thread)
{
    const auto &params950 = GetParams950Cache();
    TestMultiThread(params950.data(), params950.size(), 3);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_21) {
  // biasSecondDim != 1
  std::cout << "run case 21" << std::endl;
  TensorDesc x1_desc = TensorDesc({1, 1}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
  TensorDesc x2_desc = TensorDesc({1, 1}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
  TensorDesc scale_desc = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-5, 5);
  auto offset_desc = nullptr;
  TensorDesc pertoken_desc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
  TensorDesc bias_desc = TensorDesc({1, 128, 1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
  TensorDesc out_desc = TensorDesc({1, 1}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
  auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, offset_desc,
                      pertoken_desc, bias_desc, false, false),
                      OUTPUT(out_desc));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
  std::cout << "end case 21" << std::endl;
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_22) {
  std::cout << "run case 22" << std::endl;
  TensorDesc x1_desc = TensorDesc({1, 16, 32}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
  TensorDesc x2_desc = TensorDesc({2, 32, 16}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
  TensorDesc scale_desc = TensorDesc({16}, ACL_UINT64, ACL_FORMAT_ND).ValueRange(-5, 5);
  TensorDesc offset_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
  auto pertoken_desc = nullptr;
  TensorDesc bias_desc = TensorDesc({2, 1, 10}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
  TensorDesc out_desc = TensorDesc({2, 16, 16}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
  auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, offset_desc,
                      pertoken_desc, bias_desc, false, false),
                      OUTPUT(out_desc));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
  std::cout << "end case 22" << std::endl;
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_23)
{
    std::cout << "run case 23" << std::endl;
    TensorDesc x1_desc = TensorDesc({1, 70000}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({70000, 128}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-5, 5);
    TensorDesc out_desc = TensorDesc({1, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr, nullptr, nullptr, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
    std::cout << "run case 23" << std::endl;
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_bias_bf16_error_case_24)
{
    std::cout << "run case 24" << std::endl;
    TensorDesc x1_desc = TensorDesc({1, 16, 32}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({2, 32, 16}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({16}, ACL_UINT64, ACL_FORMAT_ND).ValueRange(-5, 5);
    TensorDesc offset_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto pertoken_desc = nullptr;
    TensorDesc bias_desc = TensorDesc({16}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc out_desc = TensorDesc({2, 16, 16}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, offset_desc,
                        pertoken_desc, bias_desc, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
    std::cout << "end case 24" << std::endl;
}


TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_wrong_bias_dtype_case_25)
{
    TensorDesc x1_desc = TensorDesc({1, 1}, ACL_INT8, ACL_FORMAT_ND, {1, 1});
    TensorDesc x2_desc = TensorDesc({1, 1}, ACL_INT8, ACL_FORMAT_ND, {1, 1});
    TensorDesc scale_desc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 1}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr, nullptr, bias_desc, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_wrong_nz_shape_case_26)
{
    TensorDesc x1_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({32, 16}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {1, 1}, 0, {10, 10, 16, 32}).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr, nullptr, nullptr, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_27)
{
    TensorDesc x1_desc = TensorDesc({64, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 280}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({280}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 280}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr, nullptr, nullptr, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_28)
{
    TensorDesc x1_desc = TensorDesc({64, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({280, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({280}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 280}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr, nullptr, nullptr, false, true),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_29)
{
    // A4W4场景无pertoken_scale时不支持transposeX1=true
    TensorDesc x1_desc = TensorDesc({8, 64}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 280}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({280}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 280}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr, nullptr, nullptr, true, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_30)
{
    TensorDesc x1_desc = TensorDesc({64, 1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 280}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({280}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 280}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr, nullptr, nullptr, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_31)
{
    // A4W4场景scale_dim需要和展开成int4后的n_dim匹配
    TensorDesc x1_desc = TensorDesc({64, 1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 35}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({35}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 280}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr, nullptr, nullptr, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_32)
{
    // A4W4场景不支持INT8输出
    TensorDesc x1_desc = TensorDesc({64, 1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 35}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({280}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 280}, ACL_INT8, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr, nullptr, nullptr, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_33)
{
    // A4W4场景无pertoken_scale时暂时只支持2维的x2输入
    TensorDesc x1_desc = TensorDesc({64, 1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({2, 8, 35}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({280}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 64, 280}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr, nullptr, nullptr, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_34)
{
    // A4W4场景无pertoken_scale时暂时只支持ND的x2输入
    TensorDesc x1_desc = TensorDesc({16, 32}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({32, 16}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ, {1, 1}, 0, {10, 10, 16, 32}).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({16}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr, nullptr, nullptr, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_35)
{
    TensorDesc x1_desc = TensorDesc({64, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({32}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr, nullptr, nullptr, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_36)
{
    TensorDesc x1_desc = TensorDesc({64, 1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({64}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr, nullptr, nullptr, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_37)
{
    // x1和x2的数据类型必须一致
    TensorDesc x1_desc = TensorDesc({64, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 280}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({280}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 280}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr, nullptr, nullptr, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_38)
{
    // x1 int4输入时内轴需要为偶数
    TensorDesc x1_desc = TensorDesc({64, 7}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({7, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({8}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr, nullptr, nullptr, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_39)
{
    // x2 int4输入时内轴需要为偶数
    TensorDesc x1_desc = TensorDesc({64, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 13}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({13}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 13}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr, nullptr, nullptr, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_40)
{
    // x1 int4输入无pertoken_scale时bias只支持1维
    TensorDesc x1_desc = TensorDesc({2, 64, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 14}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({14}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({2, 1, 14}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 64, 14}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr, nullptr, bias_desc, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_41)
{
    // 新增支持组合：A4W4_pertoken_scale_out_fp16
    TensorDesc x1_desc = TensorDesc({64, 1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc pertoken_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    TensorDesc out_desc = TensorDesc({64, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
                        pertoken_desc, nullptr, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_42)
{
  // 白盒用例：bias不支持int8数据类型
  TensorDesc x1_desc = TensorDesc({16, 681}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {16 * 681}).ValueRange(-1, 1);
  TensorDesc x2_desc = TensorDesc({681, 2298}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {681 * 2298}).ValueRange(-1, 1);
  TensorDesc scale_desc = TensorDesc({2298}, ACL_BF16, ACL_FORMAT_ND);
  TensorDesc bias_desc = TensorDesc({2298}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-5, 5);
  TensorDesc out_desc = TensorDesc({2, 128}, ACL_BF16, ACL_FORMAT_ND);
  auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
                      nullptr, bias_desc, false, false),
                      OUTPUT(out_desc));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_43)
{
  // 白盒用例：非pertoken场景下bias不支持fp16
  TensorDesc x1_desc = TensorDesc({9984, 3072}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {9984 * 3072}).ValueRange(-1, 1);
  TensorDesc x2_desc = TensorDesc({3072, 4864}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {3072 * 4864}).ValueRange(-1, 1);
  TensorDesc scale_desc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
  TensorDesc bias_desc = TensorDesc({4864}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-5, 5);
  TensorDesc out_desc = TensorDesc({2, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
  auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
                      nullptr, bias_desc, false, false),
                      OUTPUT(out_desc));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_44)
{
  // 白盒用例：非pertoken场景下当bias为fp32时，out一定为bf16
  TensorDesc x1_desc = TensorDesc({2, 512}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {2 * 512}).ValueRange(-1, 1);
  TensorDesc x2_desc = TensorDesc({512, 128}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {128 * 512}).ValueRange(-1, 1);
  TensorDesc scale_desc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
  TensorDesc bias_desc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
  TensorDesc out_desc = TensorDesc({2, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
  auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
                      nullptr, bias_desc, false, false),
                      OUTPUT(out_desc));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_45)
{
  // 白盒用例：bias为bf16时，out不能为fp16
  TensorDesc x1_desc = TensorDesc({2, 512}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {2 * 512}).ValueRange(-1, 1);
  TensorDesc x2_desc = TensorDesc({512, 128}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {128 * 512}).ValueRange(-1, 1);
  TensorDesc scale_desc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
  TensorDesc pertoken_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
  TensorDesc bias_desc = TensorDesc({128}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-5, 5);
  TensorDesc out_desc = TensorDesc({2, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
  auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
                      pertoken_desc, bias_desc, false, false),
                      OUTPUT(out_desc));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_46)
{
  // 白盒用例：bias为fp16时，out不能为bf16
  TensorDesc x1_desc = TensorDesc({2, 512}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {2 * 512}).ValueRange(-1, 1);
  TensorDesc x2_desc = TensorDesc({512, 128}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {128 * 512}).ValueRange(-1, 1);
  TensorDesc scale_desc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
  TensorDesc pertoken_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
  TensorDesc bias_desc = TensorDesc({128}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-5, 5);
  TensorDesc out_desc = TensorDesc({2, 128}, ACL_BF16, ACL_FORMAT_ND);
  auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
                      pertoken_desc, bias_desc, false, false),
                      OUTPUT(out_desc));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_47)
{
  // 白盒用例：bias为fp32时，out不能为int8
  TensorDesc x1_desc = TensorDesc({2, 512}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {2 * 512}).ValueRange(-1, 1);
  TensorDesc x2_desc = TensorDesc({512, 128}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {128 * 512}).ValueRange(-1, 1);
  TensorDesc scale_desc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
  TensorDesc bias_desc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
  TensorDesc out_desc = TensorDesc({2, 128}, ACL_INT8, ACL_FORMAT_ND);
  auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
                      nullptr, bias_desc, false, false),
                      OUTPUT(out_desc));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_48)
{
  // 白盒用例：scale为bf16时，out不能为fp16
  TensorDesc x1_desc = TensorDesc({2, 512}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {2 * 512}).ValueRange(-1, 1);
  TensorDesc x2_desc = TensorDesc({512, 128}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {128 * 512}).ValueRange(-1, 1);
  TensorDesc scale_desc = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND);
  TensorDesc pertoken_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
  TensorDesc bias_desc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
  TensorDesc out_desc = TensorDesc({2, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
  auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
                      pertoken_desc, bias_desc, false, false),
                      OUTPUT(out_desc));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_49)
// {
//   // 新增支持数据类型组合：scale_fp32_bias_fp32_out_fp16
//   TensorDesc x1_desc = TensorDesc({2, 512}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {2 * 512}).ValueRange(-1, 1);
//   TensorDesc x2_desc = TensorDesc({512, 128}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {128 * 512}).ValueRange(-1, 1);
//   TensorDesc scale_desc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
//   TensorDesc pertoken_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
//   TensorDesc bias_desc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
//   TensorDesc out_desc = TensorDesc({2, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
//   auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
//                       pertoken_desc, bias_desc, false, false),
//                       OUTPUT(out_desc));
//   uint64_t workspace_size = 0;
//   aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//   EXPECT_EQ(aclRet, ACLNN_SUCCESS);
// }

// TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_50)
// {
//   // 新增支持数据类型组合：scale_fp32_bias_fp16_out_fp16
//   TensorDesc x1_desc = TensorDesc({2, 512}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {2 * 512}).ValueRange(-1, 1);
//   TensorDesc x2_desc = TensorDesc({512, 128}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {128 * 512}).ValueRange(-1, 1);
//   TensorDesc scale_desc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
//   TensorDesc pertoken_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
//   TensorDesc bias_desc = TensorDesc({128}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-5, 5);
//   TensorDesc out_desc = TensorDesc({2, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
//   auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
//                       pertoken_desc, bias_desc, false, false),
//                       OUTPUT(out_desc));
//   uint64_t workspace_size = 0;
//   aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//   EXPECT_EQ(aclRet, ACLNN_SUCCESS);
// }

// TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_51)
// {
//   // 新增支持数据类型组合：scale_fp32_bias_fp32_out_bf16
//   TensorDesc x1_desc = TensorDesc({2, 512}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {2 * 512}).ValueRange(-1, 1);
//   TensorDesc x2_desc = TensorDesc({512, 128}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {128 * 512}).ValueRange(-1, 1);
//   TensorDesc scale_desc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
//   TensorDesc pertoken_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
//   TensorDesc bias_desc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
//   TensorDesc out_desc = TensorDesc({2, 128}, ACL_BF16, ACL_FORMAT_ND);
//   auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
//                       pertoken_desc, bias_desc, false, false),
//                       OUTPUT(out_desc));
//   uint64_t workspace_size = 0;
//   aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//   EXPECT_EQ(aclRet, ACLNN_SUCCESS);
// }

// TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_52)
// {
//   // 新增支持数据类型组合：scale_bf16_bias_fp32_out_bf16
//   TensorDesc x1_desc = TensorDesc({2, 512}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {2 * 512}).ValueRange(-1, 1);
//   TensorDesc x2_desc = TensorDesc({512, 128}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {128 * 512}).ValueRange(-1, 1);
//   TensorDesc scale_desc = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND);
//   TensorDesc pertoken_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
//   TensorDesc bias_desc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
//   TensorDesc out_desc = TensorDesc({2, 128}, ACL_BF16, ACL_FORMAT_ND);
//   auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
//                       pertoken_desc, bias_desc, false, false),
//                       OUTPUT(out_desc));
//   uint64_t workspace_size = 0;
//   aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//   EXPECT_EQ(aclRet, ACLNN_SUCCESS);
// }

// TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_torch_api_case_01)
// {
//     TensorDesc x1_desc = TensorDesc({2, 512}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {2 * 512}).ValueRange(-1, 1);
//     TensorDesc x2_desc = TensorDesc({512, 128}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {128 * 512}).ValueRange(-1, 1);
//     TensorDesc scale_desc = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND);
//     TensorDesc pertoken_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
//     TensorDesc bias_desc = TensorDesc({128}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-5, 5);
//     TensorDesc out_desc = TensorDesc({2, 128}, ACL_BF16, ACL_FORMAT_ND);
//     auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
//                         pertoken_desc, bias_desc, false, false),
//                         OUTPUT(out_desc));
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_SUCCESS);
// }

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_53)
{
  // out int32 bias非int32异常用例
  TensorDesc x1_desc = TensorDesc({2, 512}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {2 * 512}).ValueRange(-1, 1);
  TensorDesc x2_desc = TensorDesc({512, 128}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {128 * 512}).ValueRange(-1, 1);
  TensorDesc scale_desc = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND);
  TensorDesc pertoken_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
  TensorDesc bias_desc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
  TensorDesc out_desc = TensorDesc({2, 128}, ACL_INT32, ACL_FORMAT_ND);
  auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
                      nullptr, bias_desc, false, false),
                      OUTPUT(out_desc));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_54)
{
  // out int32 有pertoken,异常用例
  TensorDesc x1_desc = TensorDesc({2, 512}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {2 * 512}).ValueRange(-1, 1);
  TensorDesc x2_desc = TensorDesc({512, 128}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {128 * 512}).ValueRange(-1, 1);
  TensorDesc scale_desc = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND);
  TensorDesc pertoken_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
  TensorDesc bias_desc = TensorDesc({128}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-5, 5);
  TensorDesc out_desc = TensorDesc({2, 128}, ACL_INT32, ACL_FORMAT_ND);
  auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
                      pertoken_desc, bias_desc, false, false),
                      OUTPUT(out_desc));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_55)
// {
//     //out int32 tilingkey 0
//     TensorDesc x1_desc = TensorDesc({24, 8192}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {24 * 8192}).ValueRange(-1, 1);
//     TensorDesc x2_desc = TensorDesc({8192, 11264}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {11264 * 8192}).ValueRange(-1, 1);
//     TensorDesc scale_desc = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND);
//     TensorDesc bias_desc = TensorDesc({11264}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-5, 5);
//     TensorDesc out_desc = TensorDesc({24, 11264}, ACL_INT32, ACL_FORMAT_ND);
//     auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
//                         nullptr, bias_desc, false, false),
//                         OUTPUT(out_desc));
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_SUCCESS);
// }

// TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_56)
// {
//     //out int32 tilingkey 1000
//     TensorDesc x1_desc = TensorDesc({928, 2752}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {928 * 2752}).ValueRange(-1, 1);
//     TensorDesc x2_desc = TensorDesc({2752, 8192}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {8192 * 2752}).ValueRange(-1, 1);
//     TensorDesc scale_desc = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND);
//     TensorDesc bias_desc = TensorDesc({8192}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-5, 5);
//     TensorDesc out_desc = TensorDesc({928, 8192}, ACL_INT32, ACL_FORMAT_ND);
//     auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
//                         nullptr, bias_desc, false, false),
//                         OUTPUT(out_desc));
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_SUCCESS);
// }

// TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_57)
// {
//     //out int32 tilingkey 1100
//     TensorDesc x1_desc = TensorDesc({32768, 2560}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {32768 * 2560}).ValueRange(-1, 1);
//     TensorDesc x2_desc = TensorDesc({2560, 5120}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {5120 * 2560}).ValueRange(-1, 1);
//     TensorDesc scale_desc = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND);
//     TensorDesc bias_desc = TensorDesc({5120}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-5, 5);
//     TensorDesc out_desc = TensorDesc({32768, 5120}, ACL_INT32, ACL_FORMAT_ND);
//     auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
//                         nullptr, bias_desc, false, false),
//                         OUTPUT(out_desc));
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_SUCCESS);
// }

// TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_58)
// {
//     //out int32 tilingkey 1
//     TensorDesc x1_desc = TensorDesc({24, 8192}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {24 * 8192}).ValueRange(-1, 1);
//     TensorDesc x2_desc = TensorDesc({11264, 8192}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {11264 * 8192}).ValueRange(-1, 1);
//     TensorDesc scale_desc = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND);
//     TensorDesc bias_desc = TensorDesc({11264}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-5, 5);
//     TensorDesc out_desc = TensorDesc({24, 11264}, ACL_INT32, ACL_FORMAT_ND);
//     auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
//                         nullptr, bias_desc, false, true),
//                         OUTPUT(out_desc));
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_SUCCESS);
// }

// TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_59)
// {
//     //out int32 tilingkey 1001
//     TensorDesc x1_desc = TensorDesc({1024, 1408}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {1024 * 1408}).ValueRange(-1, 1);
//     TensorDesc x2_desc = TensorDesc({11264, 1408}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {11264 * 1408}).ValueRange(-1, 1);
//     TensorDesc scale_desc = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND);
//     TensorDesc bias_desc = TensorDesc({11264}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-5, 5);
//     TensorDesc out_desc = TensorDesc({1024, 11264}, ACL_INT32, ACL_FORMAT_ND);
//     auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
//                         nullptr, bias_desc, false, true),
//                         OUTPUT(out_desc));
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_SUCCESS);
// }

// TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_60)
// {
//     //out int32 tilingkey 1101
//     TensorDesc x1_desc = TensorDesc({32768, 2560}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {32768 * 2560}).ValueRange(-1, 1);
//     TensorDesc x2_desc = TensorDesc({5120, 2560}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {5120 * 2560}).ValueRange(-1, 1);
//     TensorDesc scale_desc = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND);
//     TensorDesc bias_desc = TensorDesc({5120}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-5, 5);
//     TensorDesc out_desc = TensorDesc({32768, 5120}, ACL_INT32, ACL_FORMAT_ND);
//     auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
//                         nullptr, bias_desc, false, true),
//                         OUTPUT(out_desc));
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_SUCCESS);
// }

// TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_61)
// {
//     //out int32 tilingkey 10
//     TensorDesc x1_desc = TensorDesc({1164, 16}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {16 * 1164}).ValueRange(-1, 1);
//     TensorDesc x2_desc = TensorDesc({1164, 6656}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {1164, 6656}).ValueRange(-1, 1);
//     TensorDesc scale_desc = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND);
//     TensorDesc bias_desc = TensorDesc({6656}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-5, 5);
//     TensorDesc out_desc = TensorDesc({16, 6656}, ACL_INT32, ACL_FORMAT_ND);
//     auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
//                         nullptr, bias_desc, true, false),
//                         OUTPUT(out_desc));
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_SUCCESS);
// }

// TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_62)
// {
//     //out int32 tilingkey 1010
//     TensorDesc x1_desc = TensorDesc({1408, 1024}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {1024 * 1408}).ValueRange(-1, 1);
//     TensorDesc x2_desc = TensorDesc({1408, 11264}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {1408 * 11264}).ValueRange(-1, 1);
//     TensorDesc scale_desc = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND);
//     TensorDesc bias_desc = TensorDesc({11264}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-5, 5);
//     TensorDesc out_desc = TensorDesc({1024, 11264}, ACL_INT32, ACL_FORMAT_ND);
//     auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
//                         nullptr, bias_desc, true, false),
//                         OUTPUT(out_desc));
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_SUCCESS);
// }

// TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_63)
// {
//     //out int32 tilingkey 1110
//     TensorDesc x1_desc = TensorDesc({2560, 32768}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {32768 * 2560}).ValueRange(-1, 1);
//     TensorDesc x2_desc = TensorDesc({2560, 5120}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {2560 * 5120}).ValueRange(-1, 1);
//     TensorDesc scale_desc = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND);
//     TensorDesc bias_desc = TensorDesc({5120}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-5, 5);
//     TensorDesc out_desc = TensorDesc({32768, 5120}, ACL_INT32, ACL_FORMAT_ND);
//     auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
//                         nullptr, bias_desc, true, false),
//                         OUTPUT(out_desc));
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_SUCCESS);
// }

// TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_64)
// {
//     //out int32 tilingkey 11
//     TensorDesc x1_desc = TensorDesc({6656, 16}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {16 * 6656}).ValueRange(-1, 1);
//     TensorDesc x2_desc = TensorDesc({4480, 6656}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {4480 * 6656}).ValueRange(-1, 1);
//     TensorDesc scale_desc = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND);
//     TensorDesc bias_desc = TensorDesc({4480}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-5, 5);
//     TensorDesc out_desc = TensorDesc({16, 4480}, ACL_INT32, ACL_FORMAT_ND);
//     auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
//                         nullptr, bias_desc, true, true),
//                         OUTPUT(out_desc));
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_SUCCESS);
// }

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_65)
{
    //out int32 tilingkey 1011
    TensorDesc x1_desc = TensorDesc({1408, 1024}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {1024 * 1408}).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({11264, 1408}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {1, 1}, 0, {44, 352, 32, 32}).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({11264}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-5, 5);
    TensorDesc out_desc = TensorDesc({1024, 11264}, ACL_INT32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
                        nullptr, bias_desc, true, true),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_66)
{
    //out int32 tilingkey 1111
    TensorDesc x1_desc = TensorDesc({2560, 32768}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {32768 * 2560}).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({5120, 2560}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {1, 1}, 0, {80, 160, 32, 32}).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({5120}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-5, 5);
    TensorDesc out_desc = TensorDesc({32768, 5120}, ACL_INT32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
                        nullptr, bias_desc, true, true),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_67)
{
    // 新增支持组合：A4W4_pertoken_scale_out_bf16
    TensorDesc x1_desc = TensorDesc({64, 1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc pertoken_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    TensorDesc out_desc = TensorDesc({64, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
                        pertoken_desc, nullptr, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_68)
{
    //A4W4有pertoken_scale不支持transposex1=True
    TensorDesc x1_desc = TensorDesc({8, 64}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 280}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({280}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc pertoken_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    TensorDesc out_desc = TensorDesc({64, 280}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
                        pertoken_desc, nullptr, true, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_69)
{
    // A4W4 pertoken_scale 不支持3维x2输入
    TensorDesc x1_desc = TensorDesc({64, 1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({2, 8, 35}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({280}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc pertoken_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    TensorDesc out_desc = TensorDesc({2, 64, 280}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
                        pertoken_desc, nullptr, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}


TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_70)
{
    // A4W4 pertoken_scale 不支持NZ x2输入
    TensorDesc x1_desc = TensorDesc({128, 128}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({128, 128}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ, {128, 1}, 0, {2, 8, 16, 64}).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc pertoken_desc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    TensorDesc out_desc = TensorDesc({128, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
                        pertoken_desc, nullptr, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_71)
{
    // A4W4 pertoken_scale 不支持3维bias
    TensorDesc x1_desc = TensorDesc({2, 64, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 14}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({14}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc pertoken_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    TensorDesc bias_desc = TensorDesc({2, 1, 14}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 64, 14}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
                        pertoken_desc, bias_desc, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B4_test_case_72)
{
    // x1 nz transdata
    TensorDesc x1_desc = TensorDesc({320, 3696}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {320, 3696}).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({3696, 8192}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {1, 1}, 0, {256, 231, 16, 32}).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({320, 8192}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
                        nullptr, nullptr, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B4_test_case_73)
{
    // x1 nz transdata, m out of range
    TensorDesc x1_desc = TensorDesc({92, 3696}, ACL_INT8, ACL_FORMAT_ND, {1, 1}, 0, {92, 3696}).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({3696, 8192}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {1, 1}, 0, {256, 231, 16, 32}).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({92, 8192}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
                        nullptr, nullptr, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_74)
{
    // A4W4 pertoken_scale bf16 bias不支持fp16输出
    TensorDesc x1_desc = TensorDesc({2, 64, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 14}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({14}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc pertoken_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    TensorDesc bias_desc = TensorDesc({2, 1, 14}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 64, 14}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
                        pertoken_desc, bias_desc, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend910B2_test_case_75)
{
    // A4W4 pertoken_scale fp16 bias不支持bf16输出
    TensorDesc x1_desc = TensorDesc({2, 64, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 14}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({14}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc pertoken_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    TensorDesc bias_desc = TensorDesc({2, 1, 14}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 64, 14}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
                        pertoken_desc, bias_desc, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend950_A4W4_test_case_01)
{
    // A4W4 pertoken_scale out: fp16, bias: fp16, transposeX2: false
    TensorDesc x1_desc = TensorDesc({64, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 14}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({14}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc pertoken_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    TensorDesc bias_desc = TensorDesc({14}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 14}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
                        pertoken_desc, bias_desc, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend950_A4W4_test_case_02)
{
    // A4W4 pertoken_scale out: fp16, bias: fp16, transposeX2: true
    TensorDesc x1_desc = TensorDesc({64, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({14, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({14}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc pertoken_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    TensorDesc bias_desc = TensorDesc({14}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 14}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
                        pertoken_desc, bias_desc, false, true),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend950_A4W4_test_case_03)
{
    // A4W4 pertoken_scale out: bf16, bias: bf16, transposeX2: false
    TensorDesc x1_desc = TensorDesc({64, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 14}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({14}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc pertoken_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    TensorDesc bias_desc = TensorDesc({14}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 14}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
                        pertoken_desc, bias_desc, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend950_A4W4_test_case_04)
{
    // A4W4 pertoken_scale out: bf16, bias: bf16, transposeX2: true
    TensorDesc x1_desc = TensorDesc({64, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({14, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({14}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc pertoken_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    TensorDesc bias_desc = TensorDesc({14}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 14}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
                        pertoken_desc, bias_desc, false, true),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend950_A4W4_test_case_05)
{
    // A4W4 perchannel out: int32, bias: int32, transposeX2: false
    TensorDesc x1_desc = TensorDesc({64, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 14}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({14}, ACL_INT64, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({14}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 14}, ACL_INT32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
                        nullptr, bias_desc, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend950_A4W4_test_case_06)
{
    // A4W4 pertoken_scale out: int32, bias: fp16, transposeX2: false
    TensorDesc x1_desc = TensorDesc({64, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 14}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({14}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc pertoken_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    TensorDesc bias_desc = TensorDesc({14}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 14}, ACL_INT32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
                        pertoken_desc, bias_desc, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV4_test, ascend950_A4W4_test_case_07)
{
    // A4W4 perchannel out: int32, bias: int32, transposeX2: false
    TensorDesc x1_desc = TensorDesc({2, 64, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 14}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({14}, ACL_INT64, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({14}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 64, 14}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV4, INPUT(x1_desc, x2_desc, scale_desc, nullptr,
                        nullptr, bias_desc, false, false),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}
