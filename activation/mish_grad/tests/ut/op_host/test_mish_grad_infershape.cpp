/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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
#include "../../../op_graph/mish_grad_proto.h"

using namespace ge;

class MishGradTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MishGradTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MishGradTest TearDown" << std::endl; }
};

TEST_F(MishGradTest, mish_grad_infershape_test_float16)
{
    ge::op::MishGrad op;

    std::vector<std::pair<int64_t, int64_t>> shape_range = {{1, 16}, {1, 16}};
    auto tensor_desc = create_desc_shape_range({-1, -1}, ge::DT_FLOAT16, ge::FORMAT_ND, {16, 16}, ge::FORMAT_ND,
                                               shape_range);
    op.UpdateInputDesc("grad", tensor_desc);
    op.UpdateInputDesc("x", tensor_desc);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_desc = op.GetOutputDesc("x_grad");
    auto output_shape = output_desc.GetShape();
    EXPECT_EQ(output_shape.GetDimNum(), 2);
    std::vector<int64_t> expected_output_shape = {-1, -1};
    EXPECT_EQ(output_shape.GetDims(), expected_output_shape);
}

TEST_F(MishGradTest, mish_grad_infershape_test_float32)
{
    ge::op::MishGrad op;

    std::vector<std::pair<int64_t, int64_t>> shape_range = {{1, 128}, {1, 256}};
    auto tensor_desc = create_desc_shape_range({-1, -1}, ge::DT_FLOAT, ge::FORMAT_ND, {128, 256}, ge::FORMAT_ND,
                                               shape_range);
    op.UpdateInputDesc("grad", tensor_desc);
    op.UpdateInputDesc("x", tensor_desc);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_desc = op.GetOutputDesc("x_grad");
    auto output_shape = output_desc.GetShape();
    EXPECT_EQ(output_shape.GetDimNum(), 2);
    std::vector<int64_t> expected_output_shape = {-1, -1};
    EXPECT_EQ(output_shape.GetDims(), expected_output_shape);
}

TEST_F(MishGradTest, mish_grad_infershape_test_bf16)
{
    ge::op::MishGrad op;

    std::vector<std::pair<int64_t, int64_t>> shape_range = {{1, 64}, {1, 64}};
    auto tensor_desc = create_desc_shape_range({-1, -1}, ge::DT_BF16, ge::FORMAT_ND, {64, 64}, ge::FORMAT_ND,
                                               shape_range);
    op.UpdateInputDesc("grad", tensor_desc);
    op.UpdateInputDesc("x", tensor_desc);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_desc = op.GetOutputDesc("x_grad");
    auto output_shape = output_desc.GetShape();
    EXPECT_EQ(output_shape.GetDimNum(), 2);
    std::vector<int64_t> expected_output_shape = {-1, -1};
    EXPECT_EQ(output_shape.GetDims(), expected_output_shape);
}

TEST_F(MishGradTest, mish_grad_infershape_test_3d)
{
    ge::op::MishGrad op;

    std::vector<std::pair<int64_t, int64_t>> shape_range = {{1, 32}, {1, 64}, {1, 128}};
    auto tensor_desc = create_desc_shape_range({-1, -1, -1}, ge::DT_FLOAT16, ge::FORMAT_ND, {32, 64, 128},
                                               ge::FORMAT_ND, shape_range);
    op.UpdateInputDesc("grad", tensor_desc);
    op.UpdateInputDesc("x", tensor_desc);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_desc = op.GetOutputDesc("x_grad");
    auto output_shape = output_desc.GetShape();
    EXPECT_EQ(output_shape.GetDimNum(), 3);
}

TEST_F(MishGradTest, mish_grad_infershape_test_4d_nchw)
{
    ge::op::MishGrad op;

    std::vector<std::pair<int64_t, int64_t>> shape_range = {{1, 2}, {1, 64}, {112, 112}, {112, 112}};
    auto tensor_desc = create_desc_shape_range({-1, -1, -1, -1}, ge::DT_FLOAT16, ge::FORMAT_NCHW, {2, 64, 112, 112},
                                               ge::FORMAT_NCHW, shape_range);
    op.UpdateInputDesc("grad", tensor_desc);
    op.UpdateInputDesc("x", tensor_desc);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_desc = op.GetOutputDesc("x_grad");
    auto output_shape = output_desc.GetShape();
    EXPECT_EQ(output_shape.GetDimNum(), 4);
}

TEST_F(MishGradTest, mish_grad_infershape_test_5d)
{
    ge::op::MishGrad op;

    std::vector<std::pair<int64_t, int64_t>> shape_range = {{1, 2}, {1, 4}, {8, 8}, {16, 16}, {32, 32}};
    auto tensor_desc = create_desc_shape_range({-1, -1, -1, -1, -1}, ge::DT_FLOAT, ge::FORMAT_NCDHW, {2, 4, 8, 16, 32},
                                               ge::FORMAT_NCDHW, shape_range);
    op.UpdateInputDesc("grad", tensor_desc);
    op.UpdateInputDesc("x", tensor_desc);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_desc = op.GetOutputDesc("x_grad");
    auto output_shape = output_desc.GetShape();
    EXPECT_EQ(output_shape.GetDimNum(), 5);
}

TEST_F(MishGradTest, mish_grad_infershape_test_empty)
{
    ge::op::MishGrad op;

    auto tensor_desc = create_desc_shape_range({0, 0}, ge::DT_FLOAT, ge::FORMAT_ND, {0, 0}, ge::FORMAT_ND, {});
    op.UpdateInputDesc("grad", tensor_desc);
    op.UpdateInputDesc("x", tensor_desc);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_desc = op.GetOutputDesc("x_grad");
    auto output_shape = output_desc.GetShape();
    EXPECT_EQ(output_shape.GetDimNum(), 2);
    std::vector<int64_t> expected_output_shape = {0, 0};
    EXPECT_EQ(output_shape.GetDims(), expected_output_shape);
}

TEST_F(MishGradTest, mish_grad_infershape_test_scalar)
{
    ge::op::MishGrad op;

    auto tensor_desc = create_desc_shape_range({}, ge::DT_FLOAT, ge::FORMAT_ND, {}, ge::FORMAT_ND, {});
    op.UpdateInputDesc("grad", tensor_desc);
    op.UpdateInputDesc("x", tensor_desc);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_desc = op.GetOutputDesc("x_grad");
    auto output_shape = output_desc.GetShape();
    EXPECT_EQ(output_shape.GetDimNum(), 0);
}

TEST_F(MishGradTest, mish_grad_infershape_test_large)
{
    ge::op::MishGrad op;

    std::vector<std::pair<int64_t, int64_t>> shape_range = {{1024, 1024}, {1024, 1024}};
    auto tensor_desc = create_desc_shape_range({-1, -1}, ge::DT_FLOAT16, ge::FORMAT_ND, {1024, 1024}, ge::FORMAT_ND,
                                               shape_range);
    op.UpdateInputDesc("grad", tensor_desc);
    op.UpdateInputDesc("x", tensor_desc);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_desc = op.GetOutputDesc("x_grad");
    auto output_shape = output_desc.GetShape();
    EXPECT_EQ(output_shape.GetDimNum(), 2);
}

TEST_F(MishGradTest, mish_grad_infershape_gert_test_float16)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MishGrad")->infer_shape;
    gert::Shape input_shape_grad = {16, 16};
    gert::Shape input_shape_x = {16, 16};
    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape_grad, &input_shape_x})
                      .OutputShapes({&output_shape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(MishGradTest, mish_grad_infershape_gert_test_float32)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MishGrad")->infer_shape;
    gert::Shape input_shape_grad = {32, 64, 128};
    gert::Shape input_shape_x = {32, 64, 128};
    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape_grad, &input_shape_x})
                      .OutputShapes({&output_shape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(MishGradTest, mish_grad_infershape_gert_test_bf16)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MishGrad")->infer_shape;
    gert::Shape input_shape_grad = {64, 64};
    gert::Shape input_shape_x = {64, 64};
    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input_shape_grad, &input_shape_x})
                      .OutputShapes({&output_shape})
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(MishGradTest, mish_grad_infershape_gert_test_with_tanhx)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MishGrad")->infer_shape;
    gert::Shape input_shape_grad = {16, 16};
    gert::Shape input_shape_x = {16, 16};
    gert::Shape input_shape_tanhx = {16, 16};
    gert::Shape output_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&input_shape_grad, &input_shape_x, &input_shape_tanhx})
                      .OutputShapes({&output_shape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}
class MishGradInferDataTypeTest : public testing::TestWithParam<ge::DataType> {};

TEST_P(MishGradInferDataTypeTest, mish_grad_inferdatatype_test)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("MishGrad");
    ASSERT_NE(opImpl, nullptr);
    auto inferDataTypeFunc = opImpl->infer_datatype;
    ASSERT_NE(inferDataTypeFunc, nullptr);

    ge::DataType inputDtype = GetParam();
    ge::DataType outputDtype = ge::DT_UNDEFINED;
    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(3, 1)
                      .NodeInputTd(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes({&inputDtype, &inputDtype, &inputDtype})
                      .OutputDataTypes({&outputDtype})
                      .Build();
    auto context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferDataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), inputDtype);
}

INSTANTIATE_TEST_SUITE_P(MishGradInferDataTypeSuite, MishGradInferDataTypeTest,
                         testing::Values(ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT));
