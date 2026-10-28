/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>
#include <fstream>
#include <limits>
#include <vector>
#include "gtest/gtest.h"

#include "../../../op_api/aclnn_quant_matmul_activation_quant.h"
#include "../../../op_api/quant_matmul_activation_quant_util.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"
#include "../../../../../tests/ut/common/ut_string_utils.h"

using namespace std;
using namespace ut_str;
using namespace op;

struct QuantMatmulActivationQuantTestParam {
    string caseName;
    string x1ShapeStr;
    string x1DtypeStr;
    string x1FormatStr;
    string x1StorageStr;
    string x2ShapeStr;
    string x2DtypeStr;
    string x2FormatStr;
    string x2StorageStr;
    string x1ScaleShapeStr;
    string x1ScaleDtypeStr;
    string x1ScaleFormatStr;
    string x1ScaleStorageStr;
    string x2ScaleShapeStr;
    string x2ScaleDtypeStr;
    string x2ScaleFormatStr;
    string x2ScaleStorageStr;
    string biasShapeStr;
    string biasDtypeStr;
    string yShapeStr;
    string yDtypeStr;
    string yFormatStr;
    string yStorageStr;
    string yScaleShapeStr;
    string yScaleDtypeStr;
    string yScaleFormatStr;
    string transposeX1Str;
    string transposeX2Str;
    string groupSizeStr;
    string activationType;
    string quantMode;
    string roundMode;
    string scaleAlgStr;
    string dstTypeMaxStr;
    string expectRetStr;
};

static TensorDesc BuildTensorDesc(const string& shapeStr, const string& dtypeStr, const string& formatStr,
                                  const string& storageStr)
{
    if (shapeStr.empty() && dtypeStr.empty()) {
        return TensorDesc();
    }
    auto shape = ParseInt64Vec(shapeStr);
    auto dtype = ParseAclDataType(dtypeStr);
    auto format = ParseAclFormat(formatStr);
    auto storage = ParseInt64Vec(storageStr);
    if (!storage.empty()) {
        return TensorDesc(shape, dtype, format, {}, 0, storage);
    }
    return TensorDesc(shape, dtype, format);
}

static std::vector<std::string> g_csvLoadErrors;

static vector<QuantMatmulActivationQuantTestParam> GetParams()
{
    vector<QuantMatmulActivationQuantTestParam> params;
    string rootPath(ut_str::GetExeDirPath() + "../../../../");
    string casePath(rootPath + "matmul/quant_matmul_activation_quant/tests/ut/op_api/"
                               "test_aclnn_quant_matmul_activation_quant.csv");
    ifstream csvData(casePath, ios::in);
    if (!csvData.is_open()) {
        g_csvLoadErrors.push_back("cannot open case file: " + casePath);
        return params;
    }

    string line;
    bool skipHeader = true;
    while (getline(csvData, line)) {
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
        if (cols.size() != 35UL) {
            g_csvLoadErrors.push_back("invalid CSV column count: " + line);
            continue;
        }

        QuantMatmulActivationQuantTestParam param;
        size_t idx = 0UL;
        param.caseName = Trim(cols[idx++]);
        param.x1ShapeStr = Trim(cols[idx++]);
        param.x1DtypeStr = Trim(cols[idx++]);
        param.x1FormatStr = Trim(cols[idx++]);
        param.x1StorageStr = Trim(cols[idx++]);
        param.x2ShapeStr = Trim(cols[idx++]);
        param.x2DtypeStr = Trim(cols[idx++]);
        param.x2FormatStr = Trim(cols[idx++]);
        param.x2StorageStr = Trim(cols[idx++]);
        param.x1ScaleShapeStr = Trim(cols[idx++]);
        param.x1ScaleDtypeStr = Trim(cols[idx++]);
        param.x1ScaleFormatStr = Trim(cols[idx++]);
        param.x1ScaleStorageStr = Trim(cols[idx++]);
        param.x2ScaleShapeStr = Trim(cols[idx++]);
        param.x2ScaleDtypeStr = Trim(cols[idx++]);
        param.x2ScaleFormatStr = Trim(cols[idx++]);
        param.x2ScaleStorageStr = Trim(cols[idx++]);
        param.biasShapeStr = Trim(cols[idx++]);
        param.biasDtypeStr = Trim(cols[idx++]);
        param.yShapeStr = Trim(cols[idx++]);
        param.yDtypeStr = Trim(cols[idx++]);
        param.yFormatStr = Trim(cols[idx++]);
        param.yStorageStr = Trim(cols[idx++]);
        param.yScaleShapeStr = Trim(cols[idx++]);
        param.yScaleDtypeStr = Trim(cols[idx++]);
        param.yScaleFormatStr = Trim(cols[idx++]);
        param.transposeX1Str = Trim(cols[idx++]);
        param.transposeX2Str = Trim(cols[idx++]);
        param.groupSizeStr = Trim(cols[idx++]);
        param.activationType = Trim(cols[idx++]);
        param.quantMode = Trim(cols[idx++]);
        param.roundMode = Trim(cols[idx++]);
        param.scaleAlgStr = Trim(cols[idx++]);
        param.dstTypeMaxStr = Trim(cols[idx++]);
        param.expectRetStr = Trim(cols[idx++]);
        params.push_back(param);
    }
    return params;
}

class QuantMatmulActivationQuantAclnnTest : public testing::TestWithParam<QuantMatmulActivationQuantTestParam> {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

TEST_P(QuantMatmulActivationQuantAclnnTest, CsvTest)
{
    const auto& param = GetParam();
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);

    auto x1Desc = BuildTensorDesc(param.x1ShapeStr, param.x1DtypeStr, param.x1FormatStr, param.x1StorageStr);
    auto x2Desc = BuildTensorDesc(param.x2ShapeStr, param.x2DtypeStr, param.x2FormatStr, param.x2StorageStr);
    auto x1ScaleDesc = BuildTensorDesc(param.x1ScaleShapeStr, param.x1ScaleDtypeStr, param.x1ScaleFormatStr,
                                       param.x1ScaleStorageStr);
    auto x2ScaleDesc = BuildTensorDesc(param.x2ScaleShapeStr, param.x2ScaleDtypeStr, param.x2ScaleFormatStr,
                                       param.x2ScaleStorageStr);
    auto yDesc = BuildTensorDesc(param.yShapeStr, param.yDtypeStr, param.yFormatStr, param.yStorageStr);
    auto yScaleDesc = BuildTensorDesc(param.yScaleShapeStr, param.yScaleDtypeStr, param.yScaleFormatStr, "");

    bool hasBias = !param.biasShapeStr.empty();
    auto biasDesc = hasBias ? TensorDesc(ParseInt64Vec(param.biasShapeStr), ParseAclDataType(param.biasDtypeStr),
                                         ACL_FORMAT_ND) :
                              TensorDesc();

    bool hasY = !param.yShapeStr.empty();
    bool hasYScale = !param.yScaleShapeStr.empty();

    bool transposeX1 = ParseBool(param.transposeX1Str);
    bool transposeX2 = ParseBool(param.transposeX2Str);
    int64_t groupSize = ParseInt64OrDefault(param.groupSizeStr, 0);
    int64_t scaleAlg = ParseInt64OrDefault(param.scaleAlgStr, 0);
    auto activationTypeString = param.activationType;
    auto quantModeString = param.quantMode;
    auto roundModeString = param.roundMode;
    char* activationType = activationTypeString.data();
    char* quantMode = quantModeString.data();
    char* roundMode = roundModeString.data();
    double dstTypeMax = param.dstTypeMaxStr.empty() ? 6.0 : stod(param.dstTypeMaxStr);
    aclnnStatus expectRet = ParseAclnnStatus(param.expectRetStr);

    uint64_t workspaceSize = 0;
    const auto outputs = OUTPUT(hasY ? yDesc : TensorDesc(), hasYScale ? yScaleDesc : TensorDesc());
    const auto testWorkspaceSize = [&](const auto& biasInput) {
        const auto inputs = INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, biasInput, transposeX1, transposeX2,
                                  groupSize, activationType, quantMode, roundMode, scaleAlg, dstTypeMax);
        auto ut = OP_API_UT(aclnnQuantMatmulActivationQuant, inputs, outputs);
        return ut.TestGetWorkspaceSize(&workspaceSize);
    };
    const aclnnStatus aclRet = hasBias ? testWorkspaceSize(biasDesc) : testWorkspaceSize(nullptr);

    EXPECT_EQ(aclRet, expectRet) << "caseName=" << param.caseName;
}

// Descriptor ownership and normalization invariants are tested directly;
// API shape/dtype combinations remain in the CSV-driven suite.
TEST(QuantMatmulActivationQuantChecker, ShapeSizeRejectsOverflowBeforeMultiplication)
{
    int64_t shapeSize = 0;
    EXPECT_TRUE(QBMMActivationQuant::GetPositiveShapeSize(op::Shape{2, 3, 5}, shapeSize));
    EXPECT_EQ(shapeSize, 30);
    EXPECT_TRUE(QBMMActivationQuant::GetPositiveShapeSize(op::Shape{std::numeric_limits<int64_t>::max()}, shapeSize));
    EXPECT_EQ(shapeSize, std::numeric_limits<int64_t>::max());
    EXPECT_FALSE(
        QBMMActivationQuant::GetPositiveShapeSize(op::Shape{std::numeric_limits<int64_t>::max(), 2}, shapeSize));
    EXPECT_FALSE(QBMMActivationQuant::GetPositiveShapeSize(op::Shape{2, 0}, shapeSize));
    EXPECT_FALSE(QBMMActivationQuant::GetPositiveShapeSize(op::Shape{2, -1}, shapeSize));
}

TEST(QuantMatmulActivationQuantChecker, PreprocessingRejectsMismatchedStrideRank)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    auto input = executor->AllocTensor(op::Shape{3, 5}, op::DataType::DT_FLOAT8_E4M3FN, op::Format::FORMAT_ND);
    ASSERT_NE(input, nullptr);
    input->SetViewStrides(op::Strides{1});
    QBMMActivationQuant::QuantMatmulActivationQuantWeightNzParams params{};
    params.x1 = params.x2 = params.x1Scale = params.x2Scale = input;
    params.y = params.yScale = input;
    EXPECT_EQ(QBMMActivationQuant::CheckNotEmpty(params, "QuantMatmulActivationQuant"), ACLNN_ERR_PARAM_INVALID);
}

TEST(QuantMatmulActivationQuantChecker, ViewRangeRejectsOutOfBoundsAndOverflow)
{
    struct ViewCase {
        op::Shape shape;
        op::Shape storage;
        op::Strides strides;
        int64_t offset;
        aclnnStatus expected;
        op::DataType dtype = op::DataType::DT_FLOAT8_E4M3FN;
    };
    const auto maxValue = std::numeric_limits<int64_t>::max();
    const std::vector<ViewCase> cases{
        {{3, 4}, {4, 4}, {4, 1}, 6, ACLNN_ERR_PARAM_INVALID},
        {{3, 4}, {4}, {0, 1}, 0, ACLNN_SUCCESS},
        {{2, 3}, {6}, {-3, 1}, 3, ACLNN_ERR_PARAM_INVALID},
        {{3}, {maxValue}, {maxValue / 2 + 1}, 0, ACLNN_ERR_PARAM_INVALID},
        {{2, 2}, {maxValue}, {maxValue / 2 + 1, maxValue / 2 + 1}, 0, ACLNN_ERR_PARAM_INVALID},
        {{2, 4}, {3, 4}, {4, 1}, 2, ACLNN_SUCCESS, op::DataType::DT_FLOAT4_E2M1},
        {{2, 4}, {3, 4}, {4, 1}, 1, ACLNN_ERR_PARAM_INVALID, op::DataType::DT_FLOAT4_E2M1},
    };
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    for (const auto& test : cases) {
        auto input = executor->AllocTensor(test.shape, test.dtype, op::Format::FORMAT_ND);
        ASSERT_NE(input, nullptr);
        input->SetStorageShape(test.storage);
        input->SetViewStrides(test.strides);
        input->SetViewOffset(test.offset);
        QBMMActivationQuant::QuantMatmulActivationQuantWeightNzParams params{};
        params.x1 = params.x2 = params.x1Scale = params.x2Scale = input;
        params.y = params.yScale = input;
        EXPECT_EQ(QBMMActivationQuant::CheckNotEmpty(params, "QuantMatmulActivationQuant"), test.expected);
    }
}

TEST(QuantMatmulActivationQuantChecker, OutputViewRangeIsValidated)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    auto input = executor->AllocTensor(op::Shape{3, 4}, op::DataType::DT_FLOAT8_E4M3FN, op::Format::FORMAT_ND);
    auto output = executor->AllocTensor(op::Shape{3, 4}, op::DataType::DT_FLOAT8_E4M3FN, op::Format::FORMAT_ND);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(output, nullptr);
    output->SetStorageShape(op::Shape{4, 4});
    output->SetViewOffset(6);
    QBMMActivationQuant::QuantMatmulActivationQuantWeightNzParams params{};
    params.x1 = params.x2 = params.x1Scale = params.x2Scale = input;
    params.y = output;
    params.yScale = input;
    EXPECT_EQ(QBMMActivationQuant::CheckNotEmpty(params, "QuantMatmulActivationQuant"), ACLNN_ERR_PARAM_INVALID);
    params.y = input;
    params.yScale = output;
    EXPECT_EQ(QBMMActivationQuant::CheckNotEmpty(params, "QuantMatmulActivationQuant"), ACLNN_ERR_PARAM_INVALID);
}

TEST(QuantMatmulActivationQuantChecker, OffsetViewsBecomeBoundedWithoutChangingCaller)
{
    struct ViewCase {
        op::Shape shape;
        op::Strides strides;
        int64_t offset;
        op::Shape normalizedShape;
        int64_t normalizedOffset;
        bool transpose;
        bool isScale = false;
    };
    const std::vector<ViewCase> cases{
        {{3, 4}, {4, 1}, 4, {3, 4}, 4, false},
        {{4, 3}, {1, 4}, 4, {3, 4}, 4, true},
        {{2, 3}, {4, 1}, 9, {2, 3}, 0, false},
        {{1, 3, 2}, {2, 2, 1}, 4, {3, 1, 2}, 4, false, true},
    };
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    for (const auto& test : cases) {
        const op::Shape storageShape{4, 4};
        const auto dtype = test.isScale ? op::DataType::DT_FLOAT8_E8M0 : op::DataType::DT_FLOAT8_E4M3FN;
        auto input = executor->AllocTensor(test.shape, dtype, op::Format::FORMAT_ND);
        ASSERT_NE(input, nullptr);
        input->SetStorageShape(storageShape);
        input->SetViewStrides(test.strides);
        input->SetViewOffset(test.offset);
        QBMMActivationQuant::QuantMatmulActivationQuantWeightNzParams params{};
        params.x1 = params.x2 = params.x1Scale = params.x2Scale = input;
        params.y = params.yScale = input;
        ASSERT_EQ(QBMMActivationQuant::CheckNotEmpty(params, "QuantMatmulActivationQuant"), ACLNN_SUCCESS);
        ASSERT_TRUE(QBMMActivationQuant::PrepareInputViews(params, executor.get()));
        auto& normalized = test.isScale ? params.x1Scale : params.x1;
        bool transpose = false;
        ASSERT_TRUE(test.isScale ? QBMMActivationQuant::MxScaleContiguousProcess(normalized, executor.get()) :
                                   QuantMatmulActivationQuantAclnnCheck::TensorContiguousProcess(normalized, transpose,
                                                                                                 executor.get()));
        EXPECT_EQ(normalized->GetViewShape(), test.normalizedShape);
        EXPECT_EQ(normalized->GetStorageShape(), test.normalizedShape);
        EXPECT_EQ(normalized->GetViewOffset(), test.normalizedOffset);
        EXPECT_EQ(transpose, test.transpose);
        EXPECT_EQ(input->GetStorageShape(), storageShape);
        EXPECT_EQ(input->GetViewShape(), test.shape);
        EXPECT_EQ(input->GetViewStrides(), test.strides);
        EXPECT_EQ(input->GetViewOffset(), test.offset);
    }
}

TEST(QuantMatmulActivationQuantChecker, PreprocessingOwnsInputDescriptors)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    auto input = executor->AllocTensor(op::Shape{3, 5}, op::DataType::DT_FLOAT8_E4M3FN, op::Format::FORMAT_ND);
    ASSERT_NE(input, nullptr);
    const op::Shape originalShape{15};
    const op::Strides strides{1, 3};
    input->SetOriginalShape(originalShape);
    input->SetViewStrides(strides);
    QBMMActivationQuant::QuantMatmulActivationQuantWeightNzParams params{};
    params.x1 = params.x2 = params.x1Scale = params.x2Scale = input;

    ASSERT_TRUE(QBMMActivationQuant::PrepareInputViews(params, executor.get()));
    for (const auto* view : {params.x1, params.x2, params.x1Scale, params.x2Scale}) {
        EXPECT_NE(view, input);
        EXPECT_EQ(view->GetViewShape(), input->GetViewShape());
        EXPECT_EQ(view->GetOriginalShape(), input->GetViewShape());
        EXPECT_EQ(view->GetStorageShape(), input->GetStorageShape());
        EXPECT_EQ(view->GetViewStrides(), strides);
    }
    EXPECT_EQ(input->GetOriginalShape(), originalShape);
    EXPECT_EQ(params.bias, nullptr);
}

TEST(QuantMatmulActivationQuantChecker, MissingExecutorReturnsFailureWithoutChangingInput)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    const aclTensor* input = executor->AllocTensor(op::Shape{3, 5}, op::DataType::DT_FLOAT8_E4M3FN,
                                                   op::Format::FORMAT_ND);
    ASSERT_NE(input, nullptr);
    const auto* original = input;
    bool transpose = false;
    EXPECT_FALSE(QuantMatmulActivationQuantAclnnCheck::TensorContiguousProcess(input, transpose, nullptr));
    EXPECT_FALSE(QuantMatmulActivationQuantAclnnCheck::NormalizeWeightNzView(input, transpose, nullptr));
    EXPECT_EQ(input, original);
    EXPECT_FALSE(transpose);
}

static const auto kCsvCases = GetParams();

TEST(QuantMatmulActivationQuantAclnnCsv, ShouldLoadValidCases)
{
    for (const auto& error : g_csvLoadErrors) {
        ADD_FAILURE() << error;
    }
    EXPECT_FALSE(kCsvCases.empty());
}

INSTANTIATE_TEST_SUITE_P(QuantMatmulActivationQuantAclnn, QuantMatmulActivationQuantAclnnTest,
                         testing::ValuesIn(kCsvCases),
                         [](const testing::TestParamInfo<QuantMatmulActivationQuantTestParam>& info) {
                             return info.param.caseName;
                         });
