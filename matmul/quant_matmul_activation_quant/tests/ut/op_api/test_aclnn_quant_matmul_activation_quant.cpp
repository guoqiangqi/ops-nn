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
#include "../../../op_api/aclnn_quant_matmul_activation_quant_weight_nz.h"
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
TEST(QuantMatmulActivationQuantBias, StridedViewsKeepLogicalShapeForBothInterfaces)
{
    // These stride/offset combinations cannot be represented by the current CSV schema.
    struct BiasViewCase {
        std::vector<int64_t> strides;
        std::vector<int64_t> storage;
        int64_t offset;
    };
    const std::vector<BiasViewCase> cases{
        {{64, 1, 1}, {128}, 0},    // Contiguous despite the singleton-axis stride; must stay [B,1,N].
        {{1, 128, 2}, {128}, 0},   // Batch/N transpose view.
        {{128, 128, 2}, {260}, 2}, // Nonzero-offset slice.
        {{0, 64, 1}, {64}, 0},     // Broadcast over batch.
    };
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    for (bool weightNz : {false, true}) {
        SCOPED_TRACE(weightNz ? "WeightNZ" : "ND");
        const auto x1Desc = TensorDesc({2, 2, 128}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
        const auto x2Desc = weightNz ?
                                TensorDesc({128, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {2, 8, 16, 32}) :
                                TensorDesc({128, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
        const auto x1ScaleDesc = TensorDesc({2, 2, 2, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
        const auto x2ScaleDesc = TensorDesc({2, 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
        const auto outputs = OUTPUT(TensorDesc({2, 2, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND),
                                    TensorDesc({2, 2, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND));
        for (size_t i = 0; i < cases.size(); ++i) {
            SCOPED_TRACE(i);
            const auto& test = cases[i];
            const auto biasDesc = TensorDesc({2, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND, test.strides, test.offset,
                                             test.storage);
            char activationType[] = "gelu_tanh";
            char quantMode[] = "mx";
            char roundMode[] = "rint";
            const auto inputs = INPUT(x1Desc, x2Desc, x1ScaleDesc, x2ScaleDesc, biasDesc, false, false, int64_t{0},
                                      activationType, quantMode, roundMode, int64_t{0}, 0.0);
            uint64_t workspaceSize = 0;
            if (weightNz) {
                auto ut = OP_API_UT(aclnnQuantMatmulActivationQuantWeightNz, inputs, outputs);
                EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
            } else {
                auto ut = OP_API_UT(aclnnQuantMatmulActivationQuant, inputs, outputs);
                EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
            }
        }
    }
}

TEST(QuantMatmulActivationQuantOutputFormat, RejectsNzScaleForBothInterfaces)
{
    // The CSV has no yScale storage-shape column. Use a complete NZ descriptor so only the format is invalid.
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    for (bool weightNz : {false, true}) {
        SCOPED_TRACE(weightNz ? "WeightNZ" : "ND");
        const auto x2Desc = weightNz ?
                                TensorDesc({128, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0, {2, 8, 16, 32}) :
                                TensorDesc({128, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
        char activationType[] = "gelu_tanh";
        char quantMode[] = "mx";
        char roundMode[] = "rint";
        const auto inputs = INPUT(TensorDesc({2, 128}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND), x2Desc,
                                  TensorDesc({2, 2, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND),
                                  TensorDesc({2, 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND), nullptr, false, false,
                                  int64_t{0}, activationType, quantMode, roundMode, int64_t{0}, 0.0);
        const auto outputs = OUTPUT(
            TensorDesc({2, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND),
            TensorDesc({2, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_FRACTAL_NZ, {}, 0, {2, 1, 1, 16, 32}));
        uint64_t workspaceSize = 0;
        if (weightNz) {
            auto ut = OP_API_UT(aclnnQuantMatmulActivationQuantWeightNz, inputs, outputs);
            EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
        } else {
            auto ut = OP_API_UT(aclnnQuantMatmulActivationQuant, inputs, outputs);
            EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
        }
    }
}

TEST(QuantMatmulActivationQuantSingletonView, SupportedModesKeepM1ForBothInterfaces)
{
    // Singleton-axis strides cannot be expressed in the CSV. Check API acceptance for the affected restrictions.
    struct ModeCase {
        aclDataType dtype;
        const char* activation;
    };
    const std::vector<ModeCase> cases{{ACL_FLOAT4_E2M1, "gelu_tanh"},
                                      {ACL_FLOAT8_E4M3FN, "gelu_tanh"},
                                      {ACL_FLOAT8_E4M3FN, "silu"},
                                      {ACL_FLOAT8_E4M3FN, "swiglu"}};
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    for (bool weightNz : {false, true}) {
        for (bool transposeX1 : {false, true}) {
            for (const auto& test : cases) {
                SCOPED_TRACE(weightNz ? "WeightNZ" : "ND");
                SCOPED_TRACE(transposeX1);
                SCOPED_TRACE(test.activation);
                SCOPED_TRACE(test.dtype);
                const bool fp4 = test.dtype == ACL_FLOAT4_E2M1;
                const auto x1Shape = transposeX1 ? std::vector<int64_t>{128, 1} : std::vector<int64_t>{1, 128};
                const auto x1Strides = transposeX1 ? std::vector<int64_t>{1, 128} : std::vector<int64_t>{1, 1};
                const auto x1ScaleShape = transposeX1 ? std::vector<int64_t>{2, 1, 2} : std::vector<int64_t>{1, 2, 2};
                const auto x2Storage = fp4 ? std::vector<int64_t>{1, 8, 16, 64} : std::vector<int64_t>{2, 8, 16, 32};
                const auto x2Desc = weightNz ?
                                        TensorDesc({128, 64}, test.dtype, ACL_FORMAT_FRACTAL_NZ, {}, 0, x2Storage) :
                                        TensorDesc({128, 64}, test.dtype, ACL_FORMAT_ND);
                std::string activationType(test.activation);
                char quantMode[] = "mx";
                char roundMode[] = "rint";
                const auto inputs = INPUT(TensorDesc(x1Shape, test.dtype, ACL_FORMAT_ND, x1Strides), x2Desc,
                                          TensorDesc(x1ScaleShape, ACL_FLOAT8_E8M0, ACL_FORMAT_ND),
                                          TensorDesc({2, 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND), nullptr, transposeX1,
                                          false, int64_t{0}, activationType.data(), quantMode, roundMode, int64_t{0},
                                          0.0);
                const int64_t outputN = activationType == "swiglu" ? 32 : 64;
                const auto outputs = OUTPUT(TensorDesc({1, outputN}, test.dtype, ACL_FORMAT_ND),
                                            TensorDesc({1, 1, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND));
                uint64_t workspaceSize = 0;
                if (weightNz) {
                    auto ut = OP_API_UT(aclnnQuantMatmulActivationQuantWeightNz, inputs, outputs);
                    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
                } else {
                    auto ut = OP_API_UT(aclnnQuantMatmulActivationQuant, inputs, outputs);
                    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
                }
            }
        }
    }
}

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
    QBMMActivationQuant::QuantMatmulActivationQuantParams params{};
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
        QBMMActivationQuant::QuantMatmulActivationQuantParams params{};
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
    QBMMActivationQuant::QuantMatmulActivationQuantParams params{};
    params.x1 = params.x2 = params.x1Scale = params.x2Scale = input;
    params.y = output;
    params.yScale = input;
    EXPECT_EQ(QBMMActivationQuant::CheckNotEmpty(params, "QuantMatmulActivationQuant"), ACLNN_ERR_PARAM_INVALID);
    params.y = input;
    params.yScale = output;
    EXPECT_EQ(QBMMActivationQuant::CheckNotEmpty(params, "QuantMatmulActivationQuant"), ACLNN_ERR_PARAM_INVALID);
}

TEST(QuantMatmulActivationQuantChecker, OutputFormatsRejectPrivateLayoutsWithoutChangingDescriptors)
{
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    auto y = executor->AllocTensor(op::Shape{2, 64}, op::DataType::DT_FLOAT8_E4M3FN, op::Format::FORMAT_ND);
    auto yScale = executor->AllocTensor(op::Shape{2, 1, 2}, op::DataType::DT_FLOAT8_E8M0, op::Format::FORMAT_ND);
    ASSERT_NE(y, nullptr);
    ASSERT_NE(yScale, nullptr);
    QBMMActivationQuant::QuantMatmulActivationQuantParams params{};
    params.y = y;
    params.yScale = yScale;
    // Check each descriptor independently; validation must preserve caller metadata.
    for (auto output : {y, yScale}) {
        const auto shape = output->GetViewShape();
        for (auto format :
             {op::Format::FORMAT_ND, op::Format::FORMAT_NCL, op::Format::FORMAT_NCHW, op::Format::FORMAT_NHWC,
              op::Format::FORMAT_HWCN, op::Format::FORMAT_NCDHW, op::Format::FORMAT_NDHWC}) {
            output->SetStorageFormat(format);
            EXPECT_EQ(QBMMActivationQuant::CheckOutputFormats(params, "QuantMatmulActivationQuant"), ACLNN_SUCCESS);
            EXPECT_EQ(output->GetStorageFormat(), format);
            EXPECT_EQ(output->GetViewShape(), shape);
        }
        for (auto format : {op::Format::FORMAT_FRACTAL_NZ, op::Format::FORMAT_NC1HWC0, op::Format::FORMAT_FRACTAL_Z}) {
            output->SetStorageFormat(format);
            EXPECT_EQ(QBMMActivationQuant::CheckOutputFormats(params, "QuantMatmulActivationQuant"),
                      ACLNN_ERR_PARAM_INVALID);
            EXPECT_EQ(output->GetStorageFormat(), format);
            EXPECT_EQ(output->GetViewShape(), shape);
        }
        output->SetStorageFormat(op::Format::FORMAT_ND);
    }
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
        bool transposeScale = false;
    };
    const std::vector<ViewCase> cases{
        {{3, 4}, {4, 1}, 4, {3, 4}, 4, false},
        {{4, 3}, {1, 4}, 4, {3, 4}, 4, true},
        {{2, 3}, {4, 1}, 9, {2, 3}, 0, false},
        {{1, 3, 2}, {2, 2, 1}, 4, {3, 1, 2}, 4, false, true, true},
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
        QBMMActivationQuant::QuantMatmulActivationQuantParams params{};
        params.x1 = params.x2 = params.x1Scale = params.x2Scale = input;
        params.y = params.yScale = input;
        ASSERT_EQ(QBMMActivationQuant::CheckNotEmpty(params, "QuantMatmulActivationQuant"), ACLNN_SUCCESS);
        ASSERT_TRUE(QBMMActivationQuant::PrepareInputViews(params, executor.get()));
        auto& normalized = test.isScale ? params.x1Scale : params.x1;
        bool transpose = false;
        ASSERT_TRUE(
            test.isScale ?
                QBMMActivationQuant::MxScaleContiguousProcess(normalized, test.transposeScale, executor.get()) :
                QuantMatmulActivationQuantAclnnCheck::TensorContiguousProcess(normalized, transpose, executor.get()));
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

TEST(QuantMatmulActivationQuantChecker, MatrixNormalizationHandlesSingletonAxesWithoutChangingCaller)
{
    struct ViewCase {
        op::Shape shape;
        op::Strides strides;
        bool transpose;
        op::Shape normalizedShape;
        bool normalizedTranspose;
    };
    const std::vector<ViewCase> cases{
        {{1, 8}, {1, 1}, false, {1, 8}, false},
        {{8, 1}, {1, 8}, false, {8, 1}, false},
        {{8, 1}, {1, 8}, true, {1, 8}, false},
        {{1, 8}, {1, 1}, true, {8, 1}, false},
        {{2, 1, 8}, {8, 1, 1}, false, {2, 1, 8}, false},
        {{2, 8, 1}, {8, 1, 8}, true, {2, 1, 8}, false},
        {{2, 1, 8}, {8, 99, 1}, false, {2, 1, 8}, false},
        {{3, 4}, {1, 3}, false, {4, 3}, true},
        {{3, 4}, {1, 3}, true, {4, 3}, false},
    };
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    for (const auto& test : cases) {
        SCOPED_TRACE(op::ToString(test.shape).GetString());
        SCOPED_TRACE(test.transpose);
        auto input = executor->AllocTensor(test.shape, op::DataType::DT_FLOAT8_E4M3FN, op::Format::FORMAT_ND);
        ASSERT_NE(input, nullptr);
        const op::Shape storageShape{test.shape.GetShapeSize() + 2};
        input->SetStorageShape(storageShape);
        input->SetViewStrides(test.strides);
        input->SetViewOffset(2);
        ASSERT_TRUE(QBMMActivationQuant::CheckViewRange(input, storageShape.GetShapeSize()));
        const aclTensor* normalized = input;
        bool transpose = test.transpose;
        ASSERT_TRUE(
            QuantMatmulActivationQuantAclnnCheck::TensorContiguousProcess(normalized, transpose, executor.get()));
        EXPECT_EQ(normalized->GetViewShape(), test.normalizedShape);
        EXPECT_EQ(normalized->GetViewOffset(), 2);
        EXPECT_EQ(normalized->GetStorage(), input->GetStorage());
        EXPECT_EQ(transpose, test.normalizedTranspose);
        EXPECT_EQ(input->GetViewShape(), test.shape);
        EXPECT_EQ(input->GetViewStrides(), test.strides);
        EXPECT_EQ(input->GetViewOffset(), 2);
        EXPECT_EQ(input->GetStorageShape(), storageShape);
    }
}

TEST(QuantMatmulActivationQuantChecker, ScaleLayoutFollowsMatrixTransposeAndMaterializesStridedViews)
{
    struct ScaleCase {
        op::Shape shape;
        op::Shape storage;
        op::Strides strides;
        int64_t offset;
        bool transposeScale;
        op::Shape expectedShape;
        bool sharesStorage;
    };
    const std::vector<ScaleCase> cases{
        {{2, 2, 2}, {8}, {4, 2, 1}, 0, false, {2, 2, 2}, true},
        {{2, 2, 2}, {8}, {2, 4, 1}, 0, false, {2, 2, 2}, false},
        {{3, 2, 2}, {12}, {2, 6, 1}, 0, false, {3, 2, 2}, false},
        {{3, 2, 2}, {16}, {2, 6, 1}, 4, true, {2, 3, 2}, true},
        {{3, 2, 2}, {12}, {4, 2, 1}, 0, true, {2, 3, 2}, false},
        // Last-axis broadcasts and slices must materialize, even when the other axes look transposed.
        {{2, 2, 2}, {7}, {2, 4, 0}, 0, true, {2, 2, 2}, false},
        {{2, 2, 2}, {9}, {2, 4, 2}, 0, true, {2, 2, 2}, false},
        {{2, 3, 2, 2}, {32}, {16, 2, 6, 1}, 2, true, {2, 2, 3, 2}, false},
        {{2, 3, 2, 2}, {12}, {0, 2, 6, 1}, 0, true, {2, 2, 3, 2}, false},
    };
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    for (const auto& test : cases) {
        SCOPED_TRACE(op::ToString(test.strides).GetString());
        auto input = executor->AllocTensor(test.shape, op::DataType::DT_FLOAT8_E8M0, op::Format::FORMAT_ND);
        ASSERT_NE(input, nullptr);
        input->SetStorageShape(test.storage);
        input->SetViewStrides(test.strides);
        input->SetViewOffset(test.offset);
        ASSERT_TRUE(QBMMActivationQuant::CheckViewRange(input, test.storage.GetShapeSize()));
        const aclTensor* normalized = input;
        ASSERT_TRUE(QBMMActivationQuant::MxScaleContiguousProcess(normalized, test.transposeScale, executor.get()));
        EXPECT_EQ(normalized->GetViewShape(), test.expectedShape);
        EXPECT_EQ(normalized->GetStorageShape(), test.expectedShape);
        EXPECT_EQ(normalized->GetStorage() == input->GetStorage(), test.sharesStorage);
        EXPECT_EQ(normalized->GetViewOffset(), test.sharesStorage ? test.offset : 0);
        EXPECT_EQ(input->GetViewShape(), test.shape);
        EXPECT_EQ(input->GetStorageShape(), test.storage);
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
    QBMMActivationQuant::QuantMatmulActivationQuantParams params{};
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
    const aclTensor* scale = executor->AllocTensor(op::Shape{2, 2, 2}, op::DataType::DT_FLOAT8_E8M0,
                                                   op::Format::FORMAT_ND);
    ASSERT_NE(scale, nullptr);
    const auto* originalScale = scale;
    EXPECT_FALSE(QBMMActivationQuant::MxScaleContiguousProcess(scale, true, nullptr));
    EXPECT_EQ(scale, originalScale);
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
