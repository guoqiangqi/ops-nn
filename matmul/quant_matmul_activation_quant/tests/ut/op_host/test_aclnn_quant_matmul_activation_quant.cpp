/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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
#include <algorithm>
#include <vector>
#include <map>
#include "gtest/gtest.h"

#include "../../../op_api/aclnn_quant_matmul_activation_quant_weight_nz.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"
#include "../../../../../tests/ut/common/ut_string_utils.h"

using namespace std;
using namespace ut_str;
using namespace op;

struct QuantMatmulActivationQuantTestParam {
    string socVersion;
    string caseName;
    vector<int64_t> x1Shape;
    vector<int64_t> x1StorageShape;
    aclDataType x1Type;
    aclFormat x1Format;
    vector<int64_t> x2Shape;
    vector<int64_t> x2StorageShape;
    aclDataType x2Type;
    aclFormat x2Format;
    vector<int64_t> x1ScaleShape;
    vector<int64_t> x1ScaleStorageShape;
    aclDataType x1ScaleType;
    aclFormat x1ScaleFormat;
    vector<int64_t> x2ScaleShape;
    vector<int64_t> x2ScaleStorageShape;
    aclDataType x2ScaleType;
    aclFormat x2ScaleFormat;
    vector<int64_t> biasShape;
    aclDataType biasType;
    vector<int64_t> yShape;
    vector<int64_t> yStorageShape;
    aclDataType yType;
    aclFormat yFormat;
    vector<int64_t> yScaleShape;
    aclDataType yScaleType;
    aclFormat yScaleFormat;
    bool transposeX1;
    bool transposeX2;
    int64_t groupSize;
    string activationType;
    string quantMode;
    string roundMode;
    int64_t scaleAlg;
    double dstTypeMax;
    aclnnStatus expectRet;
};

vector<int64_t> GenerateNZShape(const vector<int64_t>& viewShape, const aclDataType& dtype)
{
    if (viewShape.size() < 2) {
        throw invalid_argument("size of viewShape must >= 2 when create fractalNz shape, actual is " +
                               std::to_string(viewShape.size()));
    }
    int64_t c0 = 32;
    vector<int64_t> storageShape(viewShape.size() + 2, 0);
    copy(viewShape.begin(), viewShape.end() - 2, storageShape.begin());
    int64_t x = viewShape[viewShape.size() - 2];
    int64_t y = viewShape[viewShape.size() - 1];
    storageShape[storageShape.size() - 4] = ceil(static_cast<double>(y) / c0);
    storageShape[storageShape.size() - 3] = ceil(static_cast<double>(x) / 16);
    storageShape[storageShape.size() - 2] = 16;
    storageShape[storageShape.size() - 1] = c0;
    return storageShape;
}

static std::string GetRepoRootPath() { return ut_str::GetExeDirPath() + "../../../../"; }

static std::vector<QuantMatmulActivationQuantTestParam> LoadParamsFromCsv(const string& socVersion)
{
    std::vector<QuantMatmulActivationQuantTestParam> params;
    const std::string rootPath = GetRepoRootPath();
    const std::string casePath(rootPath + "matmul/quant_matmul_activation_quant/tests/ut/op_host/"
                                          "test_aclnn_quant_matmul_activation_quant.csv");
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
            for (const auto& col : cols) {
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

        QuantMatmulActivationQuantTestParam param;
        param.socVersion = row["socVersion"];
        param.caseName = row["caseName"];
        param.x1Shape = ParseInt64Vec(row["x1Shape"]);
        param.x1StorageShape = ParseInt64Vec(row["x1StorageShape"]);
        param.x1Type = ParseAclDataType(row["x1Dtype"], ACL_FLOAT8_E4M3FN);
        param.x1Format = ParseAclFormat(row["x1Format"]);
        param.x2Shape = ParseInt64Vec(row["x2Shape"]);
        param.x2StorageShape = ParseInt64Vec(row["x2StorageShape"]);
        param.x2Type = ParseAclDataType(row["x2Dtype"], ACL_FLOAT8_E4M3FN);
        param.x2Format = ParseAclFormat(row["x2Format"]);
        param.x1ScaleShape = ParseInt64Vec(row["x1ScaleShape"]);
        param.x1ScaleStorageShape = ParseInt64Vec(row["x1ScaleStorageShape"]);
        param.x1ScaleType = ParseAclDataType(row["x1ScaleDtype"], ACL_FLOAT8_E8M0);
        param.x1ScaleFormat = ParseAclFormat(row["x1ScaleFormat"]);
        param.x2ScaleShape = ParseInt64Vec(row["x2ScaleShape"]);
        param.x2ScaleStorageShape = ParseInt64Vec(row["x2ScaleStorageShape"]);
        param.x2ScaleType = ParseAclDataType(row["x2ScaleDtype"], ACL_FLOAT8_E8M0);
        param.x2ScaleFormat = ParseAclFormat(row["x2ScaleFormat"]);
        param.biasShape = ParseInt64Vec(row["biasShape"]);
        param.biasType = ParseAclDataType(row["biasDtype"], ACL_FLOAT);
        param.yShape = ParseInt64Vec(row["yShape"]);
        param.yStorageShape = ParseInt64Vec(row["yStorageShape"]);
        param.yType = ParseAclDataType(row["yDtype"], ACL_FLOAT8_E4M3FN);
        param.yFormat = ParseAclFormat(row["yFormat"]);
        param.yScaleShape = ParseInt64Vec(row["yScaleShape"]);
        param.yScaleType = ParseAclDataType(row["yScaleDtype"], ACL_FLOAT8_E8M0);
        param.yScaleFormat = ParseAclFormat(row["yScaleFormat"]);
        param.transposeX1 = ParseBool(row["transposeX1"]);
        param.transposeX2 = ParseBool(row["transposeX2"]);
        param.groupSize = row["groupSize"].empty() ? 0 : stoll(row["groupSize"]);
        param.activationType = row["activationType"];
        param.quantMode = row["quantMode"];
        param.roundMode = row["roundMode"];
        param.scaleAlg = row["scaleAlg"].empty() ? 0 : stoll(row["scaleAlg"]);
        param.dstTypeMax = row["dstTypeMax"].empty() ? 6.0 : stod(row["dstTypeMax"]);
        param.expectRet = ParseAclnnStatus(row["expectRet"]);
        params.push_back(param);
    }
    return params;
}

class QuantMatmulActivationQuantAclnnTest950 : public testing::TestWithParam<QuantMatmulActivationQuantTestParam> {
protected:
    static void SetUpTestCase() { cout << "QuantMatmulActivationQuantAclnnTest950 SetUp" << endl; }
    static void TearDownTestCase() { cout << "QuantMatmulActivationQuantAclnnTest950 TearDown" << endl; }
};

static void TestOneParamCase(const QuantMatmulActivationQuantTestParam& param)
{
    std::cout << "run case " << param.caseName << std::endl;
    SocVersionManager versionManager(SocVersion::ASCEND950);

    void* deviceAddr = nullptr;
    vector<int64_t> emptyStride;

    aclTensor* x1Desc = nullptr;
    if (!param.x1Shape.empty()) {
        const vector<int64_t> x1Stride = MakeDefaultStride(param.x1Shape);
        const vector<int64_t> x1StorageShape = param.x1StorageShape.empty() ? param.x1Shape : param.x1StorageShape;
        x1Desc = aclCreateTensor(param.x1Shape.data(), param.x1Shape.size(), param.x1Type, x1Stride.data(), 0,
                                 param.x1Format, x1StorageShape.data(), x1StorageShape.size(), deviceAddr);
    }

    aclTensor* x2Desc = nullptr;
    if (!param.x2Shape.empty()) {
        const aclFormat format = param.x2Format;
        vector<int64_t> storageShape = param.x2StorageShape;
        if (storageShape.empty()) {
            if ((format == aclFormat::ACL_FORMAT_FRACTAL_NZ_C0_32 || format == aclFormat::ACL_FORMAT_FRACTAL_NZ) &&
                param.x2Type == ACL_FLOAT8_E4M3FN) {
                storageShape = GenerateNZShape(param.x2Shape, param.x2Type);
            } else {
                storageShape = param.x2Shape;
            }
        }
        const vector<int64_t> x2Stride = MakeDefaultStride(param.x2Shape);
        x2Desc = aclCreateTensor(param.x2Shape.data(), param.x2Shape.size(), param.x2Type, x2Stride.data(), 0, format,
                                 storageShape.data(), storageShape.size(), deviceAddr);
    }

    aclTensor* x1ScaleDesc = nullptr;
    if (!param.x1ScaleShape.empty()) {
        const vector<int64_t> x1ScaleStorageShape = param.x1ScaleStorageShape.empty() ? param.x1ScaleShape :
                                                                                        param.x1ScaleStorageShape;
        x1ScaleDesc = aclCreateTensor(param.x1ScaleShape.data(), param.x1ScaleShape.size(), param.x1ScaleType,
                                      emptyStride.data(), 0, param.x1ScaleFormat, x1ScaleStorageShape.data(),
                                      x1ScaleStorageShape.size(), deviceAddr);
    }

    aclTensor* x2ScaleDesc = nullptr;
    if (!param.x2ScaleShape.empty()) {
        const vector<int64_t> x2ScaleStorageShape = param.x2ScaleStorageShape.empty() ? param.x2ScaleShape :
                                                                                        param.x2ScaleStorageShape;
        x2ScaleDesc = aclCreateTensor(param.x2ScaleShape.data(), param.x2ScaleShape.size(), param.x2ScaleType,
                                      emptyStride.data(), 0, param.x2ScaleFormat, x2ScaleStorageShape.data(),
                                      x2ScaleStorageShape.size(), deviceAddr);
    }

    aclTensor* biasDesc = nullptr;
    if (!param.biasShape.empty()) {
        biasDesc = aclCreateTensor(param.biasShape.data(), param.biasShape.size(), param.biasType, emptyStride.data(),
                                   0, aclFormat::ACL_FORMAT_ND, param.biasShape.data(), param.biasShape.size(),
                                   deviceAddr);
    }

    aclTensor* yDesc = nullptr;
    if (!param.yShape.empty()) {
        const vector<int64_t> yStorageShape = param.yStorageShape.empty() ? param.yShape : param.yStorageShape;
        const vector<int64_t> yStride = MakeDefaultStride(param.yShape);
        yDesc = aclCreateTensor(param.yShape.data(), param.yShape.size(), param.yType, yStride.data(), 0, param.yFormat,
                                yStorageShape.data(), yStorageShape.size(), deviceAddr);
    }

    aclTensor* yScaleDesc = nullptr;
    if (!param.yScaleShape.empty()) {
        const vector<int64_t> yScaleStride = MakeDefaultStride(param.yScaleShape);
        yScaleDesc = aclCreateTensor(param.yScaleShape.data(), param.yScaleShape.size(), param.yScaleType,
                                     yScaleStride.data(), 0, param.yScaleFormat, param.yScaleShape.data(),
                                     param.yScaleShape.size(), deviceAddr);
    }

    aclnnStatus aclRet;
    auto ut = OP_API_UT(aclnnQuantMatmulActivationQuantWeightNz,
                        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, biasDesc, param.transposeX1, param.transposeX2,
                              param.groupSize, param.activationType.c_str(), param.quantMode.c_str(),
                              param.roundMode.c_str(), param.scaleAlg, param.dstTypeMax),
                        OUTPUT(yDesc, yScaleDesc));
    uint64_t workspaceSize = 0;
    aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, param.expectRet) << "caseName=" << param.caseName;
    std::cout << "end case " << param.caseName << std::endl;
}

TEST_P(QuantMatmulActivationQuantAclnnTest950, ascend950_generalTest)
{
    QuantMatmulActivationQuantTestParam param = GetParam();
    TestOneParamCase(param);
}

static const std::vector<QuantMatmulActivationQuantTestParam> kCasesParams950 = LoadParamsFromCsv("Ascend950");

INSTANTIATE_TEST_SUITE_P(Ascend950_QuantMatmulActivationQuant, QuantMatmulActivationQuantAclnnTest950,
                         testing::ValuesIn(kCasesParams950));

static void ThreadFunc(const QuantMatmulActivationQuantTestParam* params, size_t testcaseNum, size_t threadIdx,
                       size_t threadNum)
{
    for (size_t idx = threadIdx; idx < testcaseNum; idx += threadNum) {
        TestOneParamCase(params[idx]);
    }
}

static void TestMultiThread(const QuantMatmulActivationQuantTestParam* params, size_t testcaseNum, size_t threadNum)
{
    std::thread threads[threadNum];
    for (size_t idx = 0; idx < threadNum; ++idx) {
        threads[idx] = std::thread(ThreadFunc, params, testcaseNum, idx, threadNum);
    }
    for (size_t idx = 0; idx < threadNum; ++idx) {
        threads[idx].join();
    }
}

TEST_F(QuantMatmulActivationQuantAclnnTest950, ascend950_multi_thread)
{
    TestMultiThread(kCasesParams950.data(), kCasesParams950.size(), 3);
}

TEST_F(QuantMatmulActivationQuantAclnnTest950, ascend950_k_mismatch_invalid)
{
    SocVersionManager versionManager(SocVersion::ASCEND950);
    TensorDesc x1Desc = TensorDesc({128, 512}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    TensorDesc x2Desc = TensorDesc({256, 256}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {16, 16, 16, 16});
    TensorDesc x1ScaleDesc = TensorDesc({128, 16}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc x2ScaleDesc = TensorDesc({8, 256}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc yDesc = TensorDesc({128, 256}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    TensorDesc yScaleDesc = TensorDesc({128, 4, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulActivationQuantWeightNz,
                        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, (aclTensor*)nullptr, false, false, 0,
                              "gelu_tanh", "mx", "rint", 0, 6.0),
                        OUTPUT(yDesc, yScaleDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(QuantMatmulActivationQuantAclnnTest950, ascend950_x1_min_dim_invalid)
{
    SocVersionManager versionManager(SocVersion::ASCEND950);
    TensorDesc x1Desc = TensorDesc({128}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    TensorDesc x2Desc = TensorDesc({512, 256}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {32, 16, 16, 16});
    TensorDesc x1ScaleDesc = TensorDesc({128, 16}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc x2ScaleDesc = TensorDesc({16, 256}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc yDesc = TensorDesc({128, 256}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    TensorDesc yScaleDesc = TensorDesc({128, 4, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulActivationQuantWeightNz,
                        INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, (aclTensor*)nullptr, false, false, 0,
                              "gelu_tanh", "mx", "rint", 0, 6.0),
                        OUTPUT(yDesc, yScaleDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(QuantMatmulActivationQuantAclnnTest950, ascend950_nullptr_x1_invalid)
{
    SocVersionManager versionManager(SocVersion::ASCEND950);
    TensorDesc x2Desc = TensorDesc({512, 256}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {16, 16, 16, 32});
    TensorDesc x1ScaleDesc = TensorDesc({128, 8, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc x2ScaleDesc = TensorDesc({8, 256, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc yDesc = TensorDesc({128, 256}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    TensorDesc yScaleDesc = TensorDesc({128, 4, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnQuantMatmulActivationQuantWeightNz,
                        INPUT((aclTensor*)nullptr, x2Desc, x1ScaleDesc, x2ScaleDesc, (aclTensor*)nullptr, false, false,
                              0, "gelu_tanh", "mx", "rint", 0, 6.0),
                        OUTPUT(yDesc, yScaleDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}
