/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include <iostream>
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "log/log.h"
#include "../../../op_graph/add_layer_norm_proto.h"

class AddLayerNorm : public testing::Test {
protected:
    void CheckOptionalOutput(bool additional_output, bool has_x);

    static void SetUpTestCase() { std::cout << "AddLayerNorm Proto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "AddLayerNorm Proto Test TearDown" << std::endl; }
};

TEST_F(AddLayerNorm, AddLayerNorm_infershape_case_0)
{
    ge::op::AddLayerNorm op;
    op.UpdateInputDesc("x1", create_desc({4, 1, 8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x2", create_desc({4, 1, 8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("beta", create_desc({8}, ge::DT_FLOAT16));

    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_y_desc = op.GetOutputDesc(0);
    auto output_mean_desc = op.GetOutputDesc(1);
    auto output_rstd_desc = op.GetOutputDesc(2);
    auto output_x_desc = op.GetOutputDesc(3);
    std::vector<int64_t> expected_y_shape = {4, 1, 8};
    std::vector<int64_t> expected_x_shape = {4, 1, 8};
    std::vector<int64_t> expected_mean_shape = {4, 1, 1};
    std::vector<int64_t> expected_rstd_shape = {4, 1, 1};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_x_desc.GetShape().GetDims(), expected_x_shape);
    EXPECT_EQ(output_mean_desc.GetShape().GetDims(), expected_mean_shape);
    EXPECT_EQ(output_rstd_desc.GetShape().GetDims(), expected_rstd_shape);
}

TEST_F(AddLayerNorm, AddLayerNorm_infershape_multi_dim_gamma)
{
    ge::op::AddLayerNorm op;
    op.UpdateInputDesc("x1", create_desc({4, 1, 8, 16}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x2", create_desc({4, 1, 8, 16}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({8, 16}, ge::DT_FLOAT16));
    op.UpdateInputDesc("beta", create_desc({8, 16}, ge::DT_FLOAT16));

    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_y_desc = op.GetOutputDesc(0);
    auto output_mean_desc = op.GetOutputDesc(1);
    auto output_rstd_desc = op.GetOutputDesc(2);
    auto output_x_desc = op.GetOutputDesc(3);
    std::vector<int64_t> expected_y_shape = {4, 1, 8, 16};
    std::vector<int64_t> expected_x_shape = {4, 1, 8, 16};
    std::vector<int64_t> expected_mean_shape = {4, 1, 1, 1};
    std::vector<int64_t> expected_rstd_shape = {4, 1, 1, 1};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_x_desc.GetShape().GetDims(), expected_x_shape);
    EXPECT_EQ(output_mean_desc.GetShape().GetDims(), expected_mean_shape);
    EXPECT_EQ(output_rstd_desc.GetShape().GetDims(), expected_rstd_shape);
}

TEST_F(AddLayerNorm, AddLayerNorm_InferDtype_mix_case_0)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("AddLayerNorm"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("AddLayerNorm")->infer_datatype;

    if (data_type_func != nullptr) {
        ge::DataType x1_ref = ge::DT_FLOAT16;
        ge::DataType x2_ref = ge::DT_FLOAT;
        ge::DataType gamma_ref = ge::DT_FLOAT;
        ge::DataType beta_ref = ge::DT_FLOAT;
        ge::DataType y_ref = ge::DT_FLOAT;
        ge::DataType mean_ref = ge::DT_FLOAT;
        ge::DataType rstd_ref = ge::DT_FLOAT;
        auto context_holder = gert::InferDataTypeContextFaker()
                                  .IrInputNum(4)
                                  .NodeIoNum(4, 3)
                                  .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .InputDataTypes({&x1_ref, &x2_ref, &gamma_ref, &beta_ref})
                                  .OutputDataTypes({&y_ref, &mean_ref, &rstd_ref})
                                  .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetOutputDataType(0), y_ref);
        EXPECT_EQ(context->GetOutputDataType(1), mean_ref);
        EXPECT_EQ(context->GetOutputDataType(2), rstd_ref);
    }
}

void AddLayerNorm::CheckOptionalOutput(bool additional_output, bool has_x)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("AddLayerNorm");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    gert::StorageShape input = {{32, 128}, {32, 128}};
    gert::StorageShape gamma = {{128}, {128}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(4, has_x ? 4 : 3)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&input, &input, &gamma, &gamma})
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-5)},
                                  {"additional_output", Ops::NN::AnyValue::CreateFrom<bool>(additional_output)}})
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    const auto expected_status = additional_output && !has_x ? ge::GRAPH_FAILED : ge::GRAPH_SUCCESS;
    ASSERT_EQ(impl->infer_shape(context), expected_status);
    if (expected_status == ge::GRAPH_SUCCESS) {
        EXPECT_EQ(*context->GetOutputShape(0), input.GetStorageShape());
        EXPECT_EQ(*context->GetOutputShape(1), gert::Shape({32, 1}));
        EXPECT_EQ(*context->GetOutputShape(2), gert::Shape({32, 1}));
        if (has_x) {
            EXPECT_EQ(*context->GetOutputShape(3), input.GetStorageShape());
        }
    }
}

TEST_F(AddLayerNorm, AddLayerNorm_infershape_disabled_without_x)
{
    ASSERT_NO_FATAL_FAILURE(CheckOptionalOutput(false, false));
}

TEST_F(AddLayerNorm, AddLayerNorm_infershape_disabled_with_x)
{
    ASSERT_NO_FATAL_FAILURE(CheckOptionalOutput(false, true));
}

TEST_F(AddLayerNorm, AddLayerNorm_infershape_enabled_without_x)
{
    ASSERT_NO_FATAL_FAILURE(CheckOptionalOutput(true, false));
}

TEST_F(AddLayerNorm, AddLayerNorm_infershape_enabled_with_x)
{
    ASSERT_NO_FATAL_FAILURE(CheckOptionalOutput(true, true));
}

TEST_F(AddLayerNorm, AddLayerNorm_InferDtype_optional_output)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("AddLayerNorm");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);
    for (bool has_x : {false, true}) {
        ge::DataType x1 = ge::DT_FLOAT16, x2 = ge::DT_FLOAT;
        ge::DataType y = ge::DT_UNDEFINED, mean = ge::DT_UNDEFINED, rstd = ge::DT_UNDEFINED;
        ge::DataType x = ge::DT_UNDEFINED;
        std::vector<void*> outputs = {&y, &mean, &rstd};
        if (has_x) {
            outputs.push_back(&x);
        }
        auto holder = gert::InferDataTypeContextFaker()
                          .IrInputNum(4)
                          .NodeIoNum(4, has_x ? 4 : 3)
                          .InputDataTypes({&x1, &x2, &x2, &x2})
                          .OutputDataTypes(outputs)
                          .Build();
        auto* context = holder.GetContext<gert::InferDataTypeContext>();
        ASSERT_EQ(impl->infer_datatype(context), ge::GRAPH_SUCCESS);
        EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
        EXPECT_EQ(context->GetOutputDataType(1), ge::DT_FLOAT);
        EXPECT_EQ(context->GetOutputDataType(2), ge::DT_FLOAT);
        if (has_x) {
            EXPECT_EQ(context->GetOutputDataType(3), ge::DT_FLOAT);
        }
    }
}
