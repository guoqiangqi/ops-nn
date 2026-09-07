/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 *
 *
 * @file test_AddRmsNorm_proto.cpp
 *
 * @brief
 *
 * @version 1.0
 *
 */
#include <gtest/gtest.h>
#include <iostream>
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "../../../op_graph/add_rms_norm_cast_proto.h"

class AddRmsNormCast : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "AddRmsNormCast Proto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "AddRmsNormCast Proto Test TearDown" << std::endl; }
};

TEST_F(AddRmsNormCast, AddRmsNormCast_infershape_case_0)
{
    ge::op::AddRmsNormCast op;
    op.UpdateInputDesc("x1", create_desc({4, 1, 8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x2", create_desc({4, 1, 8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({8}, ge::DT_FLOAT16));
    //   op.SetAttr("epsilon", 0.1);
    //   Runtime2TestParam param{{"epsilon"},{},{}};
    //   EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_y_desc = op.GetOutputDesc(0);
    auto output_rstd_desc = op.GetOutputDesc(2);
    auto output_x_desc = op.GetOutputDesc(3);
    std::vector<int64_t> expected_y_shape = {4, 1, 8};
    std::vector<int64_t> expected_rstd_shape = {4, 1, 1};
    std::vector<int64_t> expected_x_shape = {4, 1, 8};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_rstd_desc.GetShape().GetDims(), expected_rstd_shape);
    EXPECT_EQ(output_x_desc.GetShape().GetDims(), expected_x_shape);
}

TEST_F(AddRmsNormCast, AddRmsNormCast_infershape_case_1)
{
    ge::op::AddRmsNormCast op;
    op.UpdateInputDesc("x1", create_desc({-2}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x2", create_desc({-2}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({-2}, ge::DT_FLOAT16));
    //   op.SetAttr("epsilon", 0.1);
    //   Runtime2TestParam param{{"epsilon"},{},{}};
    //   EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_y_desc = op.GetOutputDesc(0);
    auto output_rstd_desc = op.GetOutputDesc(2);
    auto output_x_desc = op.GetOutputDesc(3);
    std::vector<int64_t> expected_y_shape = {-2};
    std::vector<int64_t> expected_rstd_shape = {-2};
    std::vector<int64_t> expected_x_shape = {-2};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_rstd_desc.GetShape().GetDims(), expected_rstd_shape);
    EXPECT_EQ(output_x_desc.GetShape().GetDims(), expected_x_shape);
}

TEST_F(AddRmsNormCast, AddRmsNormCast_infershape_case_2)
{
    // 0出现在norm维: x1为空tensor, rstd也必须为空tensor
    ge::op::AddRmsNormCast op;
    op.UpdateInputDesc("x1", create_desc({4, 0}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x2", create_desc({4, 0}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({0}, ge::DT_FLOAT16));
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_y_desc = op.GetOutputDesc(0);
    auto output_rstd_desc = op.GetOutputDesc(2);
    auto output_x_desc = op.GetOutputDesc(3);
    std::vector<int64_t> expected_y_shape = {4, 0};
    std::vector<int64_t> expected_rstd_shape = {0};
    std::vector<int64_t> expected_x_shape = {4, 0};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_rstd_desc.GetShape().GetDims(), expected_rstd_shape);
    EXPECT_EQ(output_x_desc.GetShape().GetDims(), expected_x_shape);
}

TEST_F(AddRmsNormCast, AddRmsNormCast_infershape_case_3)
{
    // 0出现在前几维: 按通用规则推导, rstd自然为空
    ge::op::AddRmsNormCast op;
    op.UpdateInputDesc("x1", create_desc({0, 512}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x2", create_desc({0, 512}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({512}, ge::DT_FLOAT16));
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_y_desc = op.GetOutputDesc(0);
    auto output_rstd_desc = op.GetOutputDesc(2);
    auto output_x_desc = op.GetOutputDesc(3);
    std::vector<int64_t> expected_y_shape = {0, 512};
    std::vector<int64_t> expected_rstd_shape = {0, 1};
    std::vector<int64_t> expected_x_shape = {0, 512};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_rstd_desc.GetShape().GetDims(), expected_rstd_shape);
    EXPECT_EQ(output_x_desc.GetShape().GetDims(), expected_x_shape);
}

namespace {
struct EmptyTensorInferShapeCase {
    std::string name;
    std::vector<int64_t> xShape;
    std::vector<int64_t> gammaShape;
    std::vector<int64_t> expectedRstdShape;
    bool legacyRstdWasNonEmpty;
};

std::vector<int64_t> GetLegacyRstdShape(const std::vector<int64_t>& xShape, size_t gammaDimNum)
{
    std::vector<int64_t> rstdShape(xShape.size(), 1);
    for (size_t i = 0; i < xShape.size() - gammaDimNum; ++i) {
        rstdShape[i] = xShape[i];
    }
    return rstdShape;
}

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (const int64_t dim : shape) {
        size *= dim;
    }
    return size;
}

class AddRmsNormCastEmptyTensorInferShape : public testing::TestWithParam<EmptyTensorInferShapeCase> {};

TEST_P(AddRmsNormCastEmptyTensorInferShape, ProducesContractCompliantEmptyRstd)
{
    const auto& testCase = GetParam();
    ASSERT_GE(testCase.xShape.size(), testCase.gammaShape.size());

    // The legacy keep-dims rule is reproduced here to prove which cases produced a non-empty rstd before the fix.
    const auto legacyRstdShape = GetLegacyRstdShape(testCase.xShape, testCase.gammaShape.size());
    if (testCase.legacyRstdWasNonEmpty) {
        EXPECT_GT(GetShapeSize(legacyRstdShape), 0) << testCase.name;
    } else {
        EXPECT_EQ(legacyRstdShape, testCase.expectedRstdShape) << testCase.name;
        EXPECT_EQ(GetShapeSize(legacyRstdShape), 0) << testCase.name;
    }

    ge::op::AddRmsNormCast op;
    const auto createVectorDesc = [](const std::vector<int64_t>& shape) {
        return create_desc_shape_range(shape, ge::DT_FLOAT16, ge::FORMAT_ND, shape, ge::FORMAT_ND, {});
    };
    op.UpdateInputDesc("x1", createVectorDesc(testCase.xShape));
    op.UpdateInputDesc("x2", createVectorDesc(testCase.xShape));
    op.UpdateInputDesc("gamma", createVectorDesc(testCase.gammaShape));
    ASSERT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS) << testCase.name;

    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), testCase.xShape) << testCase.name;
    EXPECT_EQ(op.GetOutputDesc(1).GetShape().GetDims(), testCase.xShape) << testCase.name;
    EXPECT_EQ(op.GetOutputDesc(2).GetShape().GetDims(), testCase.expectedRstdShape) << testCase.name;
    EXPECT_EQ(op.GetOutputDesc(3).GetShape().GetDims(), testCase.xShape) << testCase.name;
    EXPECT_EQ(GetShapeSize(testCase.expectedRstdShape), 0) << testCase.name;
}

std::vector<EmptyTensorInferShapeCase> EmptyTensorInferShapeCases()
{
    std::vector<EmptyTensorInferShapeCase> cases;
    const auto addCase = [&cases](const std::string& name, const std::vector<int64_t>& xShape, size_t gammaDimNum) {
        const size_t leadingDimNum = xShape.size() - gammaDimNum;
        const std::vector<int64_t> gammaShape(xShape.begin() + leadingDimNum, xShape.end());
        const auto legacyRstdShape = GetLegacyRstdShape(xShape, gammaDimNum);
        const bool legacyRstdWasNonEmpty = GetShapeSize(legacyRstdShape) > 0;
        const std::vector<int64_t> expectedRstdShape = legacyRstdWasNonEmpty ? std::vector<int64_t>{0} :
                                                                               legacyRstdShape;
        cases.push_back({name, xShape, gammaShape, expectedRstdShape, legacyRstdWasNonEmpty});
    };

    // Exhaust every supported x/gamma rank pair and every possible position of one zero dimension:
    // sum(rank^2), rank=1..8 => 204 cases (120 legacy regressions and 84 naturally-empty compatibility cases).
    for (size_t xRank = 1; xRank <= 8; ++xRank) {
        for (size_t gammaRank = 1; gammaRank <= xRank; ++gammaRank) {
            for (size_t zeroPos = 0; zeroPos < xRank; ++zeroPos) {
                std::vector<int64_t> xShape(xRank, 2);
                xShape[zeroPos] = 0;
                addCase("SingleZeroR" + std::to_string(xRank) + "GammaR" + std::to_string(gammaRank) + "Pos" +
                            std::to_string(zeroPos),
                        xShape, gammaRank);
            }
        }
    }

    // Multiple zeros only in normalized dimensions: the legacy rstd is non-empty and must become (0,).
    for (size_t xRank = 2; xRank <= 8; ++xRank) {
        for (size_t gammaRank = 2; gammaRank <= xRank; ++gammaRank) {
            std::vector<int64_t> xShape(xRank, 2);
            const size_t firstNormDim = xRank - gammaRank;
            xShape[firstNormDim] = 0;
            xShape[xRank - 1] = 0;
            addCase("MultiNormZeroR" + std::to_string(xRank) + "GammaR" + std::to_string(gammaRank), xShape, gammaRank);
        }
    }

    // A zero in both leading and normalized dimensions: the naturally-empty keep-dims shape must be preserved.
    for (size_t xRank = 2; xRank <= 8; ++xRank) {
        for (size_t gammaRank = 1; gammaRank < xRank; ++gammaRank) {
            std::vector<int64_t> xShape(xRank, 2);
            const size_t firstNormDim = xRank - gammaRank;
            xShape[0] = 0;
            xShape[firstNormDim] = 0;
            addCase("LeadingAndNormZeroR" + std::to_string(xRank) + "GammaR" + std::to_string(gammaRank), xShape,
                    gammaRank);
        }
    }

    // Multiple leading zeros: the naturally-empty keep-dims shape must also retain every leading dimension.
    for (size_t xRank = 3; xRank <= 8; ++xRank) {
        for (size_t gammaRank = 1; gammaRank <= xRank - 2; ++gammaRank) {
            std::vector<int64_t> xShape(xRank, 2);
            const size_t leadingDimNum = xRank - gammaRank;
            xShape[0] = 0;
            xShape[leadingDimNum - 1] = 0;
            addCase("MultiLeadingZeroR" + std::to_string(xRank) + "GammaR" + std::to_string(gammaRank), xShape,
                    gammaRank);
        }
    }
    return cases;
}

INSTANTIATE_TEST_SUITE_P(EmptyTensorGeneralization, AddRmsNormCastEmptyTensorInferShape,
                         testing::ValuesIn(EmptyTensorInferShapeCases()),
                         [](const testing::TestParamInfo<EmptyTensorInferShapeCase>& info) { return info.param.name; });
} // namespace

TEST_F(AddRmsNormCast, AddRmsNormCast_InferDtype_case_0)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("AddRmsNormCast"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("AddRmsNormCast")->infer_datatype;

    if (data_type_func != nullptr) {
        ge::DataType input_ref = ge::DT_FLOAT16;
        ge::DataType output_ref = ge::DT_FLOAT16;
        ge::DataType rstd_ref = ge::DT_FLOAT;
        auto context_holder = gert::InferDataTypeContextFaker()
                                  .IrInputNum(3)
                                  .NodeIoNum(3, 4)
                                  .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .InputDataTypes({&input_ref, &input_ref, &input_ref})
                                  .OutputDataTypes({&rstd_ref, &output_ref, &rstd_ref, &output_ref})
                                  .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetInputDataType(0), input_ref);
        EXPECT_EQ(context->GetOutputDataType(1), output_ref);
        EXPECT_EQ(context->GetOutputDataType(2), rstd_ref);
        EXPECT_EQ(context->GetOutputDataType(3), output_ref);
    }
}
