/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include "infershape_test_util.h"
#include "infer_datatype_context_faker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "ut_op_common.h"
#include "../../../op_graph/fast_gelu_proto.h"

using namespace ge;

class FastGeluTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "FastGeluTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "FastGeluTest TearDown" << std::endl; }
};

TEST_F(FastGeluTest, fast_gelu_infershape_test)
{
    ge::op::FastGelu op;

    std::vector<std::pair<int64_t, int64_t>> shape_range = {{1, 16}, {1, 16}};

    auto input_tensor = create_desc_shape_range({-1, -1}, ge::DT_FLOAT16, ge::FORMAT_ND, {16, 16}, ge::FORMAT_ND,
                                                shape_range);
    op.UpdateInputDesc("x", input_tensor);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_desc = op.GetOutputDesc("y");
    auto output_shape = output_desc.GetShape();
    EXPECT_EQ(output_shape.GetDimNum(), 2);

    std::vector<int64_t> expected_output_shape = {-1, -1};
    EXPECT_EQ(output_shape.GetDims(), expected_output_shape);
}

TEST_F(FastGeluTest, fast_gelu_infershape_test_float32)
{
    ge::op::FastGelu op;

    std::vector<std::pair<int64_t, int64_t>> shape_range = {{1, 128}, {1, 256}};

    auto input_tensor = create_desc_shape_range({-1, -1}, ge::DT_FLOAT, ge::FORMAT_ND, {128, 256}, ge::FORMAT_ND,
                                                shape_range);
    op.UpdateInputDesc("x", input_tensor);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_desc = op.GetOutputDesc("y");
    auto output_shape = output_desc.GetShape();
    EXPECT_EQ(output_shape.GetDimNum(), 2);

    std::vector<int64_t> expected_output_shape = {-1, -1};
    EXPECT_EQ(output_shape.GetDims(), expected_output_shape);
}

TEST_F(FastGeluTest, fast_gelu_infershape_test_3d)
{
    ge::op::FastGelu op;

    std::vector<std::pair<int64_t, int64_t>> shape_range = {{1, 32}, {1, 64}, {1, 128}};

    auto input_tensor = create_desc_shape_range({-1, -1, -1}, ge::DT_FLOAT16, ge::FORMAT_ND, {32, 64, 128},
                                                ge::FORMAT_ND, shape_range);
    op.UpdateInputDesc("x", input_tensor);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_desc = op.GetOutputDesc("y");
    auto output_shape = output_desc.GetShape();
    EXPECT_EQ(output_shape.GetDimNum(), 3);

    std::vector<int64_t> expected_output_shape = {-1, -1, -1};
    EXPECT_EQ(output_shape.GetDims(), expected_output_shape);
}

TEST_F(FastGeluTest, fast_gelu_infershape_test_4d_nchw)
{
    ge::op::FastGelu op;

    std::vector<std::pair<int64_t, int64_t>> shape_range = {{1, 2}, {1, 64}, {112, 112}, {112, 112}};

    auto input_tensor = create_desc_shape_range({-1, -1, -1, -1}, ge::DT_FLOAT16, ge::FORMAT_NCHW, {2, 64, 112, 112},
                                                ge::FORMAT_NCHW, shape_range);
    op.UpdateInputDesc("x", input_tensor);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_desc = op.GetOutputDesc("y");
    auto output_shape = output_desc.GetShape();
    EXPECT_EQ(output_shape.GetDimNum(), 4);
}

TEST_F(FastGeluTest, fast_gelu_infershape_test_5d)
{
    ge::op::FastGelu op;

    std::vector<std::pair<int64_t, int64_t>> shape_range = {{1, 2}, {1, 4}, {8, 8}, {16, 16}, {32, 32}};

    auto input_tensor = create_desc_shape_range({-1, -1, -1, -1, -1}, ge::DT_FLOAT, ge::FORMAT_NCDHW, {2, 4, 8, 16, 32},
                                                ge::FORMAT_NCDHW, shape_range);
    op.UpdateInputDesc("x", input_tensor);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_desc = op.GetOutputDesc("y");
    auto output_shape = output_desc.GetShape();
    EXPECT_EQ(output_shape.GetDimNum(), 5);
}

TEST_F(FastGeluTest, fast_gelu_infershape_test_empty)
{
    ge::op::FastGelu op;

    auto input_tensor = create_desc_shape_range({0, 0}, ge::DT_FLOAT, ge::FORMAT_ND, {0, 0}, ge::FORMAT_ND, {});
    op.UpdateInputDesc("x", input_tensor);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_desc = op.GetOutputDesc("y");
    auto output_shape = output_desc.GetShape();
    EXPECT_EQ(output_shape.GetDimNum(), 2);
    std::vector<int64_t> expected_output_shape = {0, 0};
    EXPECT_EQ(output_shape.GetDims(), expected_output_shape);
}

TEST_F(FastGeluTest, fast_gelu_infershape_test_scalar)
{
    ge::op::FastGelu op;

    auto input_tensor = create_desc_shape_range({}, ge::DT_FLOAT, ge::FORMAT_ND, {}, ge::FORMAT_ND, {});
    op.UpdateInputDesc("x", input_tensor);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_desc = op.GetOutputDesc("y");
    auto output_shape = output_desc.GetShape();
    EXPECT_EQ(output_shape.GetDimNum(), 0);
}

TEST_F(FastGeluTest, fast_gelu_infershape_test_large)
{
    ge::op::FastGelu op;

    std::vector<std::pair<int64_t, int64_t>> shape_range = {{1024, 1024}, {1024, 1024}};

    auto input_tensor = create_desc_shape_range({-1, -1}, ge::DT_FLOAT16, ge::FORMAT_ND, {1024, 1024}, ge::FORMAT_ND,
                                                shape_range);
    op.UpdateInputDesc("x", input_tensor);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_desc = op.GetOutputDesc("y");
    auto output_shape = output_desc.GetShape();
    EXPECT_EQ(output_shape.GetDimNum(), 2);
}

class FastGeluInferDataTypeTest : public testing::TestWithParam<ge::DataType> {};

TEST_P(FastGeluInferDataTypeTest, fast_gelu_inferdatatype_test)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("FastGelu");
    ASSERT_NE(opImpl, nullptr);
    auto inferDataTypeFunc = opImpl->infer_datatype;
    ASSERT_NE(inferDataTypeFunc, nullptr);

    ge::DataType inputDtype = GetParam();
    ge::DataType outputDtype = ge::DT_UNDEFINED;
    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(1, 1)
                      .NodeInputTd(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes({&inputDtype})
                      .OutputDataTypes({&outputDtype})
                      .Build();
    auto context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferDataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), inputDtype);
}

INSTANTIATE_TEST_SUITE_P(FastGeluInferDataTypeSuite, FastGeluInferDataTypeTest,
                         testing::Values(ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT));
