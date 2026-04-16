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
#include <fstream>
#include <gmock/gmock.h>
#include <vector>
#include <array>
#include <map>
#include "gtest/gtest.h"

#include "../../../op_host/op_api/aclnn_quant_matmul_v5.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"
#include "test_cube_util.h"

using namespace std;
using namespace op;

struct QuantBatchMatmulV5TestParam {
    string caseName;
    vector<int64_t> x1Shape;
    vector<int64_t> x2Shape;
    vector<int64_t> scaleShape;
    vector<int64_t> offsetShape;
    vector<int64_t> pertokenScaleShape;
    vector<int64_t> biasShape;
    vector<int64_t> yScaleShape;
    vector<int64_t> x1OffsetShape;
    vector<int64_t> yOffsetShape;
    vector<int64_t> outShape;
    vector<int64_t> x1_stride;
    vector<int64_t> x2_stride;
    aclDataType x1Type;
    aclDataType x2Type;
    aclDataType scaleType;
    aclDataType offsetType;
    aclDataType pertokenType;
    aclDataType biasType;
    aclDataType yScaleType;
    aclDataType x1OffsetType;
    aclDataType yOffsetType;
    aclDataType outType;
    bool transposeX1;
    bool transposeX2;
    int64_t groupSize;
    // out
    aclnnStatus expect_ret;
    aclFormat x2Format = aclFormat::ACL_FORMAT_ND;
};

class l2_QuantBatchMatmulV5_test_950 : public testing::TestWithParam<QuantBatchMatmulV5TestParam> {
protected:
    static void SetUpTestCase() { cout << "l2_QuantBatchMatmulV5_test_950 SetUp" << endl; }

    static void TearDownTestCase() { cout << "l2_QuantBatchMatmulV5_test_950 TearDown" << endl; }
};

class l2_QuantBatchMatmulV5_test_910B2 : public testing::TestWithParam<QuantBatchMatmulV5TestParam> {
protected:
    static void SetUpTestCase() { cout << "l2_QuantBatchMatmulV5_test_910B2 SetUp" << endl; }

    static void TearDownTestCase() { cout << "l2_QuantBatchMatmulV5_test_910B2 TearDown" << endl; }
};

vector<int64_t> GenerateNZShape(const vector<int64_t> &viewShape, const aclDataType &dtype) {
    if (viewShape.size() < 2) {
        throw invalid_argument("size of viewShape must >= 2 when create fractalNz shape, actual is " +
                               std::to_string(viewShape.size()));
    }
    if (dtype != ACL_FLOAT8_E4M3FN) {
        throw invalid_argument("only support dtype float8_e4m3fn when create fractalNz shape, actual is " +
                               std::to_string(static_cast<int32_t>(dtype)));
    }
    int64_t c0 = 32;
    vector<int64_t> storageShape(viewShape.size() + 2, 0);
    copy(viewShape.begin(), viewShape.end() - 2, storageShape.begin());
    // nd: (b1, b2, x, y)
    // Nz: (b1, b2, ceil(y / c0), ceil(x / 16), 16, c0)
    int64_t x = viewShape[viewShape.size() - 2];
    int64_t y = viewShape[viewShape.size() - 1];
    storageShape[storageShape.size() - 4] = ceil(static_cast<double>(y) / c0);
    storageShape[storageShape.size() - 3] = ceil(static_cast<double>(x) / 16);
    storageShape[storageShape.size() - 2] = 16;
    storageShape[storageShape.size() - 1] = c0;
    return storageShape;
}

static string Trim(const string &input)
{
    const auto beginPos = input.find_first_not_of(" \t\r\n");
    if (beginPos == string::npos) {
        return "";
    }
    const auto endPos = input.find_last_not_of(" \t\r\n");
    return input.substr(beginPos, endPos - beginPos + 1);
}

static void SplitStr2Vec(const string &input, const string &delimiter, vector<string> &output)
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

static vector<int64_t> ParseInt64Vec(const string &value)
{
    vector<int64_t> result;
    const string trimmed = Trim(value);
    if (trimmed.empty()) {
        return result;
    }
    vector<string> items;
    SplitStr2Vec(trimmed, " ", items);
    for (const auto &item : items) {
        const string token = Trim(item);
        if (!token.empty()) {
            result.push_back(stoll(token));
        }
    }
    return result;
}

static bool ParseBool(const string &value)
{
    const string trimmed = Trim(value);
    return trimmed == "true" || trimmed == "1" || trimmed == "TRUE";
}

static aclDataType ParseAclDataType(const string &value)
{
    static const map<string, aclDataType> typeMap = {
        {"ACL_FLOAT", ACL_FLOAT},
        {"ACL_FLOAT16", ACL_FLOAT16},
        {"ACL_BF16", ACL_BF16},
        {"ACL_INT8", ACL_INT8},
        {"ACL_INT32", ACL_INT32},
        {"ACL_UINT64", ACL_UINT64},
        {"ACL_HIFLOAT8", ACL_HIFLOAT8},
        {"ACL_FLOAT8_E4M3FN", ACL_FLOAT8_E4M3FN},
        {"ACL_FLOAT8_E5M2", ACL_FLOAT8_E5M2},
        {"ACL_FLOAT8_E8M0", ACL_FLOAT8_E8M0},
        {"ACL_FLOAT4_E2M1", ACL_FLOAT4_E2M1}
    };
    const auto it = typeMap.find(Trim(value));
    return it == typeMap.end() ? ACL_FLOAT : it->second;
}

static aclnnStatus ParseAclnnStatus(const string &value)
{
    static const map<string, aclnnStatus> statusMap = {
        {"ACLNN_SUCCESS", ACLNN_SUCCESS},
        {"ACLNN_ERR_PARAM_INVALID", ACLNN_ERR_PARAM_INVALID},
        {"ACLNN_ERR_PARAM_NULLPTR", ACLNN_ERR_PARAM_NULLPTR}
    };
    const auto it = statusMap.find(Trim(value));
    return it == statusMap.end() ? ACLNN_ERR_PARAM_INVALID : it->second;
}

static aclFormat ParseAclFormat(const string &value)
{
    static const map<string, aclFormat> formatMap = {
        {"ACL_FORMAT_ND", ACL_FORMAT_ND},
        {"ACL_FORMAT_FRACTAL_NZ", ACL_FORMAT_FRACTAL_NZ},
        {"ACL_FORMAT_FRACTAL_NZ_C0_32", ACL_FORMAT_FRACTAL_NZ_C0_32}
    };
    const auto it = formatMap.find(Trim(value));
    return it == formatMap.end() ? ACL_FORMAT_ND : it->second;
}

static std::vector<QuantBatchMatmulV5TestParam> LoadParamsFromCsv(const string &socVersion)
{
    std::vector<QuantBatchMatmulV5TestParam> params;
    const std::string rootPath(GetExeDirPath() + "../../../../");
    const std::string casePath(
        rootPath + "matmul/quant_batch_matmul_v4/tests/ut/op_host/test_aclnn_quant_matmul_v5_api.csv");
    std::ifstream csvData(casePath, std::ios::in);
    if (!csvData.is_open()) {
        std::cout << "cannot open case file " << casePath << ", maybe not exist" << std::endl;
        return params;
    }

    std::string line;
    std::vector<std::string> headers;
    while (std::getline(csvData, line)) {
        line = Trim(line);
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::vector<std::string> cols;
        SplitStr2Vec(line, ",", cols);
        if (headers.empty()) {
            for (const auto &col : cols) {
                headers.push_back(Trim(col));
            }
            continue;
        }
        std::map<std::string, std::string> row;
        for (size_t i = 0; i < headers.size(); ++i) {
            row[headers[i]] = i < cols.size() ? Trim(cols[i]) : "";
        }
        if (row["socVersion"] != socVersion) {
            continue;
        }
        QuantBatchMatmulV5TestParam param;
        param.caseName = row["caseName"];
        param.x1Shape = ParseInt64Vec(row["x1Shape"]);
        param.x2Shape = ParseInt64Vec(row["x2Shape"]);
        param.scaleShape = ParseInt64Vec(row["scaleShape"]);
        param.offsetShape = ParseInt64Vec(row["offsetShape"]);
        param.pertokenScaleShape = ParseInt64Vec(row["pertokenScaleShape"]);
        param.biasShape = ParseInt64Vec(row["biasShape"]);
        param.yScaleShape = ParseInt64Vec(row["yScaleShape"]);
        param.x1OffsetShape = ParseInt64Vec(row["x1OffsetShape"]);
        param.yOffsetShape = ParseInt64Vec(row["yOffsetShape"]);
        param.outShape = ParseInt64Vec(row["outShape"]);
        param.x1_stride = ParseInt64Vec(row["x1Stride"]);
        param.x2_stride = ParseInt64Vec(row["x2Stride"]);
        param.x1Type = ParseAclDataType(row["x1Type"]);
        param.x2Type = ParseAclDataType(row["x2Type"]);
        param.scaleType = ParseAclDataType(row["scaleType"]);
        param.offsetType = ParseAclDataType(row["offsetType"]);
        param.pertokenType = ParseAclDataType(row["pertokenType"]);
        param.biasType = ParseAclDataType(row["biasType"]);
        param.yScaleType = ParseAclDataType(row["yScaleType"]);
        param.x1OffsetType = ParseAclDataType(row["x1OffsetType"]);
        param.yOffsetType = ParseAclDataType(row["yOffsetType"]);
        param.outType = ParseAclDataType(row["outType"]);
        param.transposeX1 = ParseBool(row["transposeX1"]);
        param.transposeX2 = ParseBool(row["transposeX2"]);
        param.groupSize = row["groupSize"].empty() ? 0 : stoll(row["groupSize"]);
        param.expect_ret = ParseAclnnStatus(row["expectRet"]);
        param.x2Format = ParseAclFormat(row["x2Format"]);
        params.push_back(param);
    }
    return params;
}

static void TestOneParamCase(const QuantBatchMatmulV5TestParam &param)
{
    std::cout << "run case " << param.caseName << std::endl;
    std::string npuArchStr = "ascend950";
    op::NpuArchManager archManager(param.caseName.compare(0, npuArchStr.length(), npuArchStr) == 0 ? NpuArch::DAV_3510 : NpuArch::DAV_2201);
    vector<int64_t> stride;
    void* deviceAddr = nullptr;
    aclTensor* x1Desc = nullptr;
    if (param.x1Shape.size() > 0) {
        x1Desc = aclCreateTensor(param.x1Shape.data(), param.x1Shape.size(), param.x1Type, param.x1_stride.data(), 0, aclFormat::ACL_FORMAT_ND, param.x1Shape.data(), param.x1Shape.size(), deviceAddr);
    }
    aclTensor* x2Desc = nullptr;
    if (param.x2Shape.size() > 0) {
        aclFormat format = aclFormat::ACL_FORMAT_ND;
        vector<int64_t> storageShape;
        if (param.x2Format == aclFormat::ACL_FORMAT_FRACTAL_NZ_C0_32 || param.x2Format == aclFormat::ACL_FORMAT_FRACTAL_NZ) {
            format = param.x2Format;
            storageShape = GenerateNZShape(param.x2Shape, param.x1Type);
        } else {
            storageShape = param.x2Shape;
        }

        x2Desc = aclCreateTensor(param.x2Shape.data(), param.x2Shape.size(), param.x2Type, param.x2_stride.data(), 0, format, storageShape.data(), storageShape.size(), deviceAddr);
    }
    aclTensor* scaleDesc = nullptr;
    if (param.scaleShape.size() > 0) {
        scaleDesc = aclCreateTensor(param.scaleShape.data(), param.scaleShape.size(), param.scaleType, stride.data(), 0, aclFormat::ACL_FORMAT_ND, param.scaleShape.data(), param.scaleShape.size(), deviceAddr);
    }
    aclTensor* offsetDesc = nullptr;
    if (param.offsetShape.size() > 0) {
        offsetDesc = aclCreateTensor(param.offsetShape.data(), param.offsetShape.size(), param.offsetType, stride.data(), 0, aclFormat::ACL_FORMAT_ND, param.offsetShape.data(), param.offsetShape.size(), deviceAddr);
    }
    aclTensor* pertokenDesc = nullptr;
    if (param.pertokenScaleShape.size() > 0) {
        pertokenDesc = aclCreateTensor(param.pertokenScaleShape.data(), param.pertokenScaleShape.size(), param.pertokenType, stride.data(), 0, aclFormat::ACL_FORMAT_ND, param.pertokenScaleShape.data(), param.pertokenScaleShape.size(), deviceAddr);
    }
    aclTensor* biasDesc = nullptr;
    if (param.biasShape.size() > 0) {
        biasDesc = aclCreateTensor(param.biasShape.data(), param.biasShape.size(), param.biasType, stride.data(), 0, aclFormat::ACL_FORMAT_ND, param.biasShape.data(), param.biasShape.size(), deviceAddr);
    }
    aclTensor* outDesc = nullptr;
    if (param.outShape.size() > 0) {
        outDesc = aclCreateTensor(param.outShape.data(), param.outShape.size(), param.outType, stride.data(), 0, aclFormat::ACL_FORMAT_ND, param.outShape.data(), param.outShape.size(), deviceAddr);
    }
    aclTensor* yScaleDesc = nullptr;
    if (param.yScaleShape.size() > 0) {
        yScaleDesc = aclCreateTensor(param.yScaleShape.data(), param.yScaleShape.size(), param.yScaleType, stride.data(), 0, aclFormat::ACL_FORMAT_ND, param.yScaleShape.data(), param.yScaleShape.size(), deviceAddr);
    }
    aclTensor* x1OffsetDesc = nullptr;
    if (param.x1OffsetShape.size() > 0) {
        x1OffsetDesc = aclCreateTensor(param.x1OffsetShape.data(), param.x1OffsetShape.size(), param.x1OffsetType, stride.data(), 0, aclFormat::ACL_FORMAT_ND, param.x1OffsetShape.data(), param.x1OffsetShape.size(), deviceAddr);
    }
    aclTensor* yOffsetDesc = nullptr;
    if (param.yOffsetShape.size() > 0) {
        yOffsetDesc = aclCreateTensor(param.yOffsetShape.data(), param.yOffsetShape.size(), param.yOffsetType, stride.data(), 0, aclFormat::ACL_FORMAT_ND, param.yOffsetShape.data(), param.yOffsetShape.size(), deviceAddr);
    }

    aclnnStatus aclRet;
    auto ut = OP_API_UT(aclnnQuantMatmulV5,
                        INPUT(x1Desc, x2Desc, pertokenDesc, scaleDesc, yScaleDesc, x1OffsetDesc, offsetDesc, yOffsetDesc, biasDesc, param.transposeX1,
                              param.transposeX2, param.groupSize),
                        OUTPUT(outDesc));
    uint64_t workspace_size = 0;
    aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    ASSERT_EQ(aclRet, param.expect_ret);
    std::cout << "end case " << param.caseName << std::endl;
}

TEST_P(l2_QuantBatchMatmulV5_test_950, ascend950_generalTest)
{
    QuantBatchMatmulV5TestParam param = GetParam();
    TestOneParamCase(param);
}

TEST_P(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_generalTest)
{
    QuantBatchMatmulV5TestParam param = GetParam();
    TestOneParamCase(param);
}

static const std::vector<QuantBatchMatmulV5TestParam> kCasesParams950 = LoadParamsFromCsv("Ascend950");
static const std::vector<QuantBatchMatmulV5TestParam> kCasesParams910B2 = LoadParamsFromCsv("Ascend910B2");

INSTANTIATE_TEST_SUITE_P(Ascend950_QuantBatchMatmulV5, l2_QuantBatchMatmulV5_test_950, testing::ValuesIn(kCasesParams950));
INSTANTIATE_TEST_SUITE_P(Ascend910B2_QuantBatchMatmulV5, l2_QuantBatchMatmulV5_test_910B2, testing::ValuesIn(kCasesParams910B2));

static void ThreadFunc(const QuantBatchMatmulV5TestParam *params, size_t testcase_num, size_t thread_idx,
                       size_t thread_num)
{
    for (size_t idx = thread_idx; idx < testcase_num; idx += thread_num) {
        TestOneParamCase(params[idx]);
    }
}

static void TestMultiThread(const QuantBatchMatmulV5TestParam *params, size_t testcase_num, size_t thread_num)
{
    std::thread threads[thread_num];
    for (size_t idx = 0; idx < thread_num; ++idx) {
        threads[idx] = std::thread(ThreadFunc, params, testcase_num, idx, thread_num);
    }

    for (size_t idx = 0; idx < thread_num; ++idx) {
        threads[idx].join();
    }
}

// TEST_F(l2_QuantBatchMatmulV5_test_950, ascend950_multi_thread)
// {
//     // 用3个线程测试
//     TestMultiThread(kCasesParams950.data(), kCasesParams950.size(), 3);
// }

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_multi_thread)
{
    // 用3个线程测试
    TestMultiThread(kCasesParams910B2.data(), kCasesParams910B2.size(), 3);
}

// TEST_F(l2_QuantBatchMatmulV5_test_950, ascend950_case_torch_int8_in_pertensor)
// {
//     TensorDesc x1_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND, {32, 1}, 0, {12 * 32}).ValueRange(-1, 1);
//     TensorDesc x2_desc = TensorDesc({32, 64}, ACL_INT8, ACL_FORMAT_ND, {64, 1}, 0, {32 * 64}).ValueRange(-1, 1);
//     TensorDesc scale_desc = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND);
//     TensorDesc out_desc = TensorDesc({16, 64}, ACL_INT8, ACL_FORMAT_ND);
//     auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, nullptr, scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, 0),
//                         OUTPUT(out_desc));
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_SUCCESS);
// }


// TEST_F(l2_QuantBatchMatmulV5_test_950, ascend950_case_torch_fp8e4m3_in_fp32_out_double_scale)
// {
//     TensorDesc x1_desc = TensorDesc({16, 32}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND, {32, 1}, 0, {12 * 32}).ValueRange(-1, 1);
//     TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND, {64, 1}, 0, {32 * 64}).ValueRange(-1, 1);
//     TensorDesc scale_x1_desc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
//     TensorDesc scale_x2_desc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
//     TensorDesc out_desc = TensorDesc({16, 64}, ACL_FLOAT, ACL_FORMAT_ND);
//     auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, scale_x1_desc, scale_x2_desc, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, 0),
//                         OUTPUT(out_desc));
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
//     EXPECT_EQ(aclRet, ACLNN_SUCCESS);
// }

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A4W4_0)
{
    TensorDesc x1_desc = TensorDesc({64, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 280}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({280}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 280}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, nullptr, scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A4W4_1)
{
    TensorDesc x1_desc = TensorDesc({64, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({280, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({280}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 280}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, nullptr, scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr, false, true, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// MXFP4 + E8M0，x1/x2 均为 ND
TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend3510_test_mxfp4_nd_micro_scaling_ok)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    TensorDesc x1_desc = TensorDesc({2, 3072}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({1608, 3072}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x1_scale_desc = TensorDesc({2, 48, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc x2_scale_desc = TensorDesc({1608, 48, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 1608}, ACL_BF16, ACL_FORMAT_ND);
    const int64_t groupSizeMx = 32;
    auto ut = OP_API_UT(aclnnQuantMatmulV5,
                        INPUT(x1_desc, x2_desc, x1_scale_desc, x2_scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr,
                              false, true, groupSizeMx),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// MXFP4 + E8M0，x2 为 ND：允许 transposeX1=true（逻辑 m/k 与 x1 为 [2,3072]、transpose false 等价）
TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend3510_test_mxfp4_nd_micro_scaling_ok_transpose_x1)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    TensorDesc x1_desc = TensorDesc({3072, 2}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({1608, 3072}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x1_scale_desc = TensorDesc({48, 2, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc x2_scale_desc = TensorDesc({1608, 48, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 1608}, ACL_BF16, ACL_FORMAT_ND);
    const int64_t groupSizeMx = 32;
    auto ut = OP_API_UT(aclnnQuantMatmulV5,
                        INPUT(x1_desc, x2_desc, x1_scale_desc, x2_scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr,
                              true, true, groupSizeMx),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// FLOAT4+E8M0：x1/x2 内轴（view 最后一维）须为偶数 — 本例 x1 最后一维为 63
TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend3510_test_mxfp4_nd_invalid_odd_inner_axis)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    TensorDesc x1_desc = TensorDesc({16, 63}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({128, 63}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x1_scale_desc = TensorDesc({16, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc x2_scale_desc = TensorDesc({128, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 128}, ACL_BF16, ACL_FORMAT_ND);
    const int64_t groupSizeMx = 32;
    auto ut = OP_API_UT(aclnnQuantMatmulV5,
                        INPUT(x1_desc, x2_desc, x1_scale_desc, x2_scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr,
                              false, true, groupSizeMx),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// FLOAT4+E8M0：k 维须大于 2
TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend3510_test_mxfp4_nd_invalid_k_le_2)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    TensorDesc x1_desc = TensorDesc({8, 2}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({16, 2}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x1_scale_desc = TensorDesc({8, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc x2_scale_desc = TensorDesc({16, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({8, 16}, ACL_BF16, ACL_FORMAT_ND);
    const int64_t groupSizeMx = 32;
    auto ut = OP_API_UT(aclnnQuantMatmulV5,
                        INPUT(x1_desc, x2_desc, x1_scale_desc, x2_scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr,
                              false, true, groupSizeMx),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A4W4_2)
{
    // A4W4场景无pertoken_scale时不支持transposeX1=true
    TensorDesc x1_desc = TensorDesc({8, 64}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 280}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({280}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 280}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, nullptr, scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr, true, false, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A4W4_3)
{
    TensorDesc x1_desc = TensorDesc({64, 1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 280}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({280}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 280}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, nullptr, scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A4W4_4)
{
    // A4W4场景scale_dim需要和展开成int4后的n_dim匹配
    TensorDesc x1_desc = TensorDesc({64, 1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 35}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({35}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 280}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, nullptr, scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A4W4_5)
{
    // A4W4场景不支持INT8输出
    TensorDesc x1_desc = TensorDesc({64, 1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 35}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({280}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 280}, ACL_INT8, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, nullptr, scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A4W4_6)
{
    // A4W4场景无pertoken_scale时暂时只支持2维的x2输入
    TensorDesc x1_desc = TensorDesc({64, 1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({2, 8, 35}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({280}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 64, 280}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, nullptr, scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A4W4_7)
{
    // A4W4场景无pertoken_scale时暂时只支持ND的x2输入
    TensorDesc x1_desc = TensorDesc({16, 32}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({32, 16}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ, {1, 1}, 0, {10, 10, 16, 32}).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({16}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, nullptr, scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A4W4_8)
{
    TensorDesc x1_desc = TensorDesc({64, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({32}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, nullptr, scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A4W4_9)
{
    TensorDesc x1_desc = TensorDesc({64, 1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({64}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, nullptr, scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A4W4_10)
{
    // x1和x2的数据类型必须一致
    TensorDesc x1_desc = TensorDesc({64, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 280}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({280}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 280}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, nullptr, scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A4W4_11)
{
    // x1 int4输入时内轴需要为偶数
    TensorDesc x1_desc = TensorDesc({64, 7}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({7, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({8}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, nullptr, scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A4W4_12)
{
    // x2 int4输入时内轴需要为偶数
    TensorDesc x1_desc = TensorDesc({64, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 13}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({13}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 13}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, nullptr, scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A4W4_13)
{
    // x1 int4输入无pertoken_scale时bias只支持1维
    TensorDesc x1_desc = TensorDesc({2, 64, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 14}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({14}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({2, 1, 14}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 64, 14}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, nullptr, scale_desc, nullptr, nullptr, nullptr, nullptr, bias_desc, false, false, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A4W4_14)
{
    // 新增支持组合：A4W4_pertoken_scale_out_fp16
    TensorDesc x1_desc = TensorDesc({64, 1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc pertoken_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    TensorDesc out_desc = TensorDesc({64, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, pertoken_desc, scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A4W4_15)
{
    // 新增支持组合：A4W4_pertoken_scale_out_bf16
    TensorDesc x1_desc = TensorDesc({64, 1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 8}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc pertoken_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    TensorDesc out_desc = TensorDesc({64, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, pertoken_desc, scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    // EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A4W4_16)
{
    //A4W4有pertoken_scale不支持transposex1=True
    TensorDesc x1_desc = TensorDesc({8, 64}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 280}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({280}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc pertoken_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    TensorDesc out_desc = TensorDesc({64, 280}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, pertoken_desc, scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr, true, false, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A4W4_17)
{
    // A4W4 pertoken_scale 不支持3维x2输入
    TensorDesc x1_desc = TensorDesc({64, 1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({2, 8, 35}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({280}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc pertoken_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    TensorDesc out_desc = TensorDesc({2, 64, 280}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, pertoken_desc, scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}


TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A4W4_18)
{
    // A4W4 pertoken_scale 不支持NZ x2输入
    TensorDesc x1_desc = TensorDesc({128, 128}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({128, 128}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ, {128, 1}, 0, {2, 8, 16, 64}).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc pertoken_desc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    TensorDesc out_desc = TensorDesc({128, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, pertoken_desc, scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A4W4_19)
{
    // A4W4 pertoken_scale 不支持3维bias
    TensorDesc x1_desc = TensorDesc({2, 64, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 14}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({14}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc pertoken_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    TensorDesc bias_desc = TensorDesc({2, 1, 14}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 64, 14}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, pertoken_desc, scale_desc, nullptr, nullptr, nullptr, nullptr, bias_desc, false, false, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A4W4_20)
{
    // A4W4 pertoken_scale bf16 bias不支持fp16输出
    TensorDesc x1_desc = TensorDesc({2, 64, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 14}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({14}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc pertoken_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    TensorDesc bias_desc = TensorDesc({2, 1, 14}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 64, 14}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, pertoken_desc, scale_desc, nullptr, nullptr, nullptr, nullptr, bias_desc, false, false, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A4W4_21)
{
    // A4W4 pertoken_scale fp16 bias不支持bf16输出
    TensorDesc x1_desc = TensorDesc({2, 64, 8}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 14}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({14}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc pertoken_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    TensorDesc bias_desc = TensorDesc({2, 1, 14}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 64, 14}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, pertoken_desc, scale_desc, nullptr, nullptr, nullptr, nullptr, bias_desc, false, false, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A4W4_22)
{
    TensorDesc x1_desc = TensorDesc({64, 8}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 280}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({280}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({64, 280}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, nullptr, scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr, false, false, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A8W4_MSD_PerGroup_1)
{
    // A8W4 msd方案 支持fp16输出
    TensorDesc x1_desc = TensorDesc({1, 8192}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8192, 128}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1); // INT32 = INT4 * 8, 128 = 1024 / 8
    TensorDesc x1scale_desc = TensorDesc({1,1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2scale_desc = TensorDesc({32,1024}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc yoffset_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 1024}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, x1scale_desc, x2scale_desc, nullptr, nullptr, nullptr, yoffset_desc, nullptr, false, false, 256),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A8W4_MSD_PerGroup_2)
{
    // A8W4 msd方案 支持bf16输出
    TensorDesc x1_desc = TensorDesc({1, 8192}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8192, 128}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1); // INT32 = INT4 * 8, 128 = 1024 / 8
    TensorDesc x1scale_desc = TensorDesc({1,1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2scale_desc = TensorDesc({32,1024}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc yoffset_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 1024}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, x1scale_desc, x2scale_desc, nullptr, nullptr, nullptr, yoffset_desc, nullptr, false, false, 256),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A8W4_MSD_PerGroup_3)
{
    // A8W4 msd方案 x1scale_desc shape 必须是[m,1]
    TensorDesc x1_desc = TensorDesc({1, 8192}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8192, 128}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1); // INT32 = INT4 * 8, 128 = 1024 / 8
    TensorDesc x1scale_desc = TensorDesc({1,100}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2scale_desc = TensorDesc({32,1024}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc yoffset_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 1024}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, x1scale_desc, x2scale_desc, nullptr, nullptr, nullptr, yoffset_desc, nullptr, false, false, 256),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A8W4_MSD_PerGroup_4)
{
    // A8W4 msd方案 x1scale_desc shape 必须是[m,1]
    TensorDesc x1_desc = TensorDesc({1, 8192}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8192, 128}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1); // INT32 = INT4 * 8, 128 = 1024 / 8
    TensorDesc x1scale_desc = TensorDesc({100,1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2scale_desc = TensorDesc({32,1024}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc yoffset_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 1024}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, x1scale_desc, x2scale_desc, nullptr, nullptr, nullptr, yoffset_desc, nullptr, false, false, 256),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A8W4_MSD_PerGroup_5)
{
    // A8W4 msd方案 x1_desc shpae [1] 必须等于 x2_desc shape [0]
    TensorDesc x1_desc = TensorDesc({1, 8191}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8192, 128}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1); // INT32 = INT4 * 8, 128 = 1024 / 8
    TensorDesc x1scale_desc = TensorDesc({1,1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2scale_desc = TensorDesc({32,1024}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc yoffset_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 1024}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, x1scale_desc, x2scale_desc, nullptr, nullptr, nullptr, yoffset_desc, nullptr, false, false, 256),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A8W4_MSD_PerGroup_6)
{
    // A8W4 msd方案 x2scale_desc shape 必须为 [k // 256, n]
    TensorDesc x1_desc = TensorDesc({1, 8192}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8192, 128}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1); // INT32 = INT4 * 8, 128 = 1024 / 8
    TensorDesc x1scale_desc = TensorDesc({1,1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2scale_desc = TensorDesc({31,1024}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc yoffset_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 1024}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, x1scale_desc, x2scale_desc, nullptr, nullptr, nullptr, yoffset_desc, nullptr, false, false, 256),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A8W4_MSD_PerGroup_7)
{
    // A8W4 msd方案 x2scale_desc shape 必须为 [k // 256, n]
    TensorDesc x1_desc = TensorDesc({1, 8192}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8192, 128}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1); // INT32 = INT4 * 8, 128 = 1024 / 8
    TensorDesc x1scale_desc = TensorDesc({1,1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2scale_desc = TensorDesc({32,1025}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc yoffset_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 1024}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, x1scale_desc, x2scale_desc, nullptr, nullptr, nullptr, yoffset_desc, nullptr, false, false, 256),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A8W4_MSD_PerGroup_8)
{
    // A8W4 msd方案 out_desc shape 必须是 [m,n]
    TensorDesc x1_desc = TensorDesc({1, 8192}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8192, 128}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1); // INT32 = INT4 * 8, 128 = 1024 / 8
    TensorDesc x1scale_desc = TensorDesc({1,1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2scale_desc = TensorDesc({32,1024}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc yoffset_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({100, 1024}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, x1scale_desc, x2scale_desc, nullptr, nullptr, nullptr, yoffset_desc, nullptr, false, false, 256),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A8W4_MSD_PerGroup_9)
{
    // A8W4 msd方案 out_desc shape 必须是 [m,n]
    TensorDesc x1_desc = TensorDesc({1, 8192}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8192, 128}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1); // INT32 = INT4 * 8, 128 = 1024 / 8
    TensorDesc x1scale_desc = TensorDesc({1,1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2scale_desc = TensorDesc({32,1024}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc yoffset_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 1025}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, x1scale_desc, x2scale_desc, nullptr, nullptr, nullptr, yoffset_desc, nullptr, false, false, 256),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A8W4_MSD_PerGroup_10)
{
    // A8W4 msd方案 x1scale_desc 类型必须是FLOAT
    TensorDesc x1_desc = TensorDesc({1, 8192}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8192, 128}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1); // INT32 = INT4 * 8, 128 = 1024 / 8
    TensorDesc x1scale_desc = TensorDesc({1,1}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc x2scale_desc = TensorDesc({32,1024}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc yoffset_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 1024}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, x1scale_desc, x2scale_desc, nullptr, nullptr, nullptr, yoffset_desc, nullptr, false, false, 256),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A8W4_MSD_PerGroup_11)
{
    // A8W4 msd方案 x2scale_desc 类型必须是 UINT64
    TensorDesc x1_desc = TensorDesc({1, 8192}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8192, 128}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1); // INT32 = INT4 * 8, 128 = 1024 / 8
    TensorDesc x1scale_desc = TensorDesc({1,1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2scale_desc = TensorDesc({32,1024}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc yoffset_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 1024}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, x1scale_desc, x2scale_desc, nullptr, nullptr, nullptr, yoffset_desc, nullptr, false, false, 256),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A8W4_MSD_PerGroup_12)
{
    // A8W4 msd方案 yoffset_desc 类型必须是 FLOAT
    TensorDesc x1_desc = TensorDesc({1, 8192}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8192, 128}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1); // INT32 = INT4 * 8, 128 = 1024 / 8
    TensorDesc x1scale_desc = TensorDesc({1,1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2scale_desc = TensorDesc({32,1024}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc yoffset_desc = TensorDesc({1024}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 1024}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, x1scale_desc, x2scale_desc, nullptr, nullptr, nullptr, yoffset_desc, nullptr, false, false, 256),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A8W4_MSD_PerGroup_13)
{
    // A8W4 msd方案 out_desc类型必须是 FLOAT16 / BF16
    TensorDesc x1_desc = TensorDesc({1, 8192}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8192, 128}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1); // INT32 = INT4 * 8, 128 = 1024 / 8
    TensorDesc x1scale_desc = TensorDesc({1,1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2scale_desc = TensorDesc({32,1024}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc yoffset_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 1024}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, x1scale_desc, x2scale_desc, nullptr, nullptr, nullptr, yoffset_desc, nullptr, false, false, 256),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A8W4_MSD_PerGroup_14)
{
    // A8W4 msd方案 x2 shape的n维度没有65535限制
    TensorDesc x1_desc = TensorDesc({1, 8192}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8192, 10000}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1); // INT32 = INT4 * 8, 128 = 1024 / 8
    TensorDesc x1scale_desc = TensorDesc({1,1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2scale_desc = TensorDesc({32,80000}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc yoffset_desc = TensorDesc({80000}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 80000}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, x1scale_desc, x2scale_desc, nullptr, nullptr, nullptr, yoffset_desc, nullptr, false, false, 256),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A8W4_MSD_PerGroup_15)
{
    // A8W4 msd方案 x2 shape的x2NDim 必须大于1
    TensorDesc x1_desc = TensorDesc({1, 8192}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8192, 0}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1); // INT32 = INT4 * 8, 128 = 1024 / 8
    TensorDesc x1scale_desc = TensorDesc({1,1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2scale_desc = TensorDesc({32,1024}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc yoffset_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 1024}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, x1scale_desc, x2scale_desc, nullptr, nullptr, nullptr, yoffset_desc, nullptr, false, false, 256),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A8W4_MSD_PerChannel_1)
{
    // A8W4 msd方案 支持fp16输出
    TensorDesc x1_desc = TensorDesc({1, 8192}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8192, 128}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1); // INT32 = INT4 * 8, 128 = 1024 / 8
    TensorDesc x1scale_desc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2scale_desc = TensorDesc({1024}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc yoffset_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 1024}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, x1scale_desc, x2scale_desc, nullptr, nullptr, nullptr, yoffset_desc, nullptr, false, false, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A8W4_MSD_PerChannel_2)
{
    // A8W4 msd方案 支持bf16输出
    TensorDesc x1_desc = TensorDesc({1, 8192}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8192, 128}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-1, 1); // INT32 = INT4 * 8, 128 = 1024 / 8
    TensorDesc x1scale_desc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2scale_desc = TensorDesc({1024}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc yoffset_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 1024}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, x1scale_desc, x2scale_desc, nullptr, nullptr, nullptr, yoffset_desc, nullptr, false, false, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A4W4_PERGROUP_1)
{
    // A4W4 pergroup方案, m轴=1
    TensorDesc x1_desc = TensorDesc({1, 5120}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({20480, 5120}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x1scale_desc = TensorDesc({1,1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2scale_desc = TensorDesc({20,20480}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc x2offset_desc = TensorDesc({20,20480}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 20480}, ACL_BF16, ACL_FORMAT_ND);
    int64_t groupSize = 256L | (1L << 16) | (1L << 32); // groupSizeK | (groupSizeN << 16) | (groupSizeM << 32)
    auto ut = OP_API_UT(
        aclnnQuantMatmulV5,
        INPUT(
            x1_desc, x2_desc, x1scale_desc, x2scale_desc, nullptr, nullptr, x2offset_desc, nullptr, nullptr, false,
            true, groupSize),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A4W4_PERGROUP_2)
{
    // A4W4 pergroup方案, m轴=7
    TensorDesc x1_desc = TensorDesc({7, 5120}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({20480, 5120}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x1scale_desc = TensorDesc({7,1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2scale_desc = TensorDesc({20,20480}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc x2offset_desc = TensorDesc({20,20480}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({7, 20480}, ACL_BF16, ACL_FORMAT_ND);
    int64_t groupSize = 256L | (1L << 16) | (1L << 32); // groupSizeK | (groupSizeN << 16) | (groupSizeM << 32)
    auto ut = OP_API_UT(
        aclnnQuantMatmulV5,
        INPUT(
            x1_desc, x2_desc, x1scale_desc, x2scale_desc, nullptr, nullptr, x2offset_desc, nullptr, nullptr, false,
            true, groupSize),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A4W4_PERGROUP_3)
{
    // A4W4 pergroup方案, m轴=8
    TensorDesc x1_desc = TensorDesc({8, 5120}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({20480, 5120}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x1scale_desc = TensorDesc({8,1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2scale_desc = TensorDesc({20,20480}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc x2offset_desc = TensorDesc({20,20480}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({8, 20480}, ACL_BF16, ACL_FORMAT_ND);
    int64_t groupSize = 256L | (1L << 16) | (1L << 32); // groupSizeK | (groupSizeN << 16) | (groupSizeM << 32)
    auto ut = OP_API_UT(
        aclnnQuantMatmulV5,
        INPUT(
            x1_desc, x2_desc, x1scale_desc, x2scale_desc, nullptr, nullptr, x2offset_desc, nullptr, nullptr, false,
            true, groupSize),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_910B2, ascend910B2_test_case_A4W4_PERGROUP_4)
{
    // A4W4 pergroup方案, m轴=9
    TensorDesc x1_desc = TensorDesc({9, 5120}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({20480, 5120}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x1scale_desc = TensorDesc({9,1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2scale_desc = TensorDesc({20,20480}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc x2offset_desc = TensorDesc({20,20480}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({9, 20480}, ACL_BF16, ACL_FORMAT_ND);
    int64_t groupSize = 256L | (1L << 16) | (1L << 32); // groupSizeK | (groupSizeN << 16) | (groupSizeM << 32)
    auto ut = OP_API_UT(
        aclnnQuantMatmulV5,
        INPUT(
            x1_desc, x2_desc, x1scale_desc, x2scale_desc, nullptr, nullptr, x2offset_desc, nullptr, nullptr, false,
            true, groupSize),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_QuantBatchMatmulV5_test_950, ascend910D_A4W4_test_case_PERTOKEN_PERGROUP_0)
{
    // A4W4 pertoken-pergroup_scale out: bf16
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    TensorDesc x1_desc = TensorDesc({9, 1024}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({256, 1024}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x1scale_desc = TensorDesc({9,1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2scale_desc = TensorDesc({4, 256}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2offset_desc = TensorDesc({4, 256}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({9, 256}, ACL_BF16, ACL_FORMAT_ND);
    int64_t groupSize = 256L;
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, x1scale_desc, x2scale_desc, nullptr, nullptr, x2offset_desc, nullptr, nullptr, false, true, groupSize), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_QuantBatchMatmulV5_test_950, ascend910D_A4W4_test_case_PERTOKEN_PERGROUP_1)
{
    // A4W4 pertoken-pergroup_scale out: float16
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    TensorDesc x1_desc = TensorDesc({9, 1024}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({256, 1024}, ACL_INT4, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x1scale_desc = TensorDesc({9,1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2scale_desc = TensorDesc({4, 256}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2offset_desc = TensorDesc({4, 256}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({9, 256}, ACL_FLOAT16, ACL_FORMAT_ND);
    int64_t groupSize = 256L;
    auto ut = OP_API_UT(aclnnQuantMatmulV5, INPUT(x1_desc, x2_desc, x1scale_desc, x2scale_desc, nullptr, nullptr, x2offset_desc, nullptr, nullptr, false, true, groupSize), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}