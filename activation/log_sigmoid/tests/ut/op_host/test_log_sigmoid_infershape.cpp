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
#include <vector>
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "../../../op_graph/log_sigmoid_proto.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"
#include "platform/platform_info.h"

class LogSigmoidTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "log_sigmoid test SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "log_sigmoid test TearDown" << std::endl;
    }
};

TEST_F(LogSigmoidTest, log_sigmoid_infershape_test)
{
    ge::op::LogSigmoid op;

    std::vector<std::pair<int64_t, int64_t>> shape_range = {{1, 16}, {1, 16}};

    auto tensor_desc =
        create_desc_shape_range({-1, -1}, ge::DT_FLOAT16, ge::FORMAT_ND, {16, 16}, ge::FORMAT_ND, shape_range);
    op.UpdateInputDesc("grad", tensor_desc);
    op.UpdateInputDesc("x", tensor_desc);
    auto ret = op.InferShapeAndType();
    ASSERT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_desc = op.GetOutputDescByName("y");
    std::vector<int64_t> expected_output_shape = {-1, -1};
    ASSERT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);

    auto output0_desc = op.GetOutputDescByName("y");
    ASSERT_EQ(output0_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(LogSigmoidTest, log_sigmoid_infershape_test_float32)
{
    ge::op::LogSigmoid op;

    std::vector<std::pair<int64_t, int64_t>> shape_range = {{1, 128}, {1, 256}};

    auto tensor_desc =
        create_desc_shape_range({-1, -1}, ge::DT_FLOAT, ge::FORMAT_ND, {128, 256}, ge::FORMAT_ND, shape_range);
    op.UpdateInputDesc("grad", tensor_desc);
    op.UpdateInputDesc("x", tensor_desc);
    ASSERT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_desc = op.GetOutputDescByName("y");
    ASSERT_EQ(output_desc.GetDataType(), ge::DT_FLOAT);
}

TEST_F(LogSigmoidTest, log_sigmoid_infershape_test_3d)
{
    ge::op::LogSigmoid op;

    std::vector<std::pair<int64_t, int64_t>> shape_range = {{1, 32}, {1, 64}, {1, 128}};

    auto tensor_desc =
        create_desc_shape_range({-1, -1, -1}, ge::DT_FLOAT16, ge::FORMAT_ND, {32, 64, 128}, ge::FORMAT_ND, shape_range);
    op.UpdateInputDesc("grad", tensor_desc);
    op.UpdateInputDesc("x", tensor_desc);
    ASSERT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_desc = op.GetOutputDescByName("y");
    ASSERT_EQ(output_desc.GetShape().GetDimNum(), 3);
}

TEST_F(LogSigmoidTest, log_sigmoid_infershape_test_4d_nchw)
{
    ge::op::LogSigmoid op;

    std::vector<std::pair<int64_t, int64_t>> shape_range = {{1, 2}, {1, 64}, {112, 112}, {112, 112}};

    auto tensor_desc = create_desc_shape_range(
        {-1, -1, -1, -1}, ge::DT_FLOAT16, ge::FORMAT_NCHW, {2, 64, 112, 112}, ge::FORMAT_NCHW, shape_range);
    op.UpdateInputDesc("grad", tensor_desc);
    op.UpdateInputDesc("x", tensor_desc);
    ASSERT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_desc = op.GetOutputDescByName("y");
    ASSERT_EQ(output_desc.GetDataType(), ge::DT_FLOAT16);
}

TEST_F(LogSigmoidTest, log_sigmoid_infershape_test_5d)
{
    ge::op::LogSigmoid op;

    std::vector<std::pair<int64_t, int64_t>> shape_range = {{1, 2}, {1, 4}, {8, 8}, {16, 16}, {32, 32}};

    auto tensor_desc = create_desc_shape_range(
        {-1, -1, -1, -1, -1}, ge::DT_FLOAT, ge::FORMAT_NCDHW, {2, 4, 8, 16, 32}, ge::FORMAT_NCDHW, shape_range);
    op.UpdateInputDesc("grad", tensor_desc);
    op.UpdateInputDesc("x", tensor_desc);
    ASSERT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_desc = op.GetOutputDescByName("y");
    ASSERT_EQ(output_desc.GetShape().GetDimNum(), 5);
}

TEST_F(LogSigmoidTest, log_sigmoid_infershape_test_empty)
{
    ge::op::LogSigmoid op;

    auto tensor_desc = create_desc_shape_range({0, 0}, ge::DT_FLOAT, ge::FORMAT_ND, {0, 0}, ge::FORMAT_ND, {});
    op.UpdateInputDesc("grad", tensor_desc);
    op.UpdateInputDesc("x", tensor_desc);
    ASSERT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_desc = op.GetOutputDescByName("y");
    std::vector<int64_t> expected_output_shape = {0, 0};
    ASSERT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(LogSigmoidTest, log_sigmoid_infershape_test_scalar)
{
    ge::op::LogSigmoid op;

    auto tensor_desc = create_desc_shape_range({}, ge::DT_FLOAT, ge::FORMAT_ND, {}, ge::FORMAT_ND, {});
    op.UpdateInputDesc("grad", tensor_desc);
    op.UpdateInputDesc("x", tensor_desc);
    ASSERT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_desc = op.GetOutputDescByName("y");
    ASSERT_EQ(output_desc.GetShape().GetDimNum(), 0);
}

TEST_F(LogSigmoidTest, log_sigmoid_infershape_test_large)
{
    ge::op::LogSigmoid op;

    std::vector<std::pair<int64_t, int64_t>> shape_range = {{1024, 1024}, {1024, 1024}};

    auto tensor_desc =
        create_desc_shape_range({-1, -1}, ge::DT_FLOAT16, ge::FORMAT_ND, {1024, 1024}, ge::FORMAT_ND, shape_range);
    op.UpdateInputDesc("grad", tensor_desc);
    op.UpdateInputDesc("x", tensor_desc);
    ASSERT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_desc = op.GetOutputDescByName("y");
    ASSERT_EQ(output_desc.GetDataType(), ge::DT_FLOAT16);
}