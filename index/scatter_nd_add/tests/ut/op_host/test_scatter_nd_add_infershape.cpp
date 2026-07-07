/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

/*!
 * \file test_scatter_nd_add_infershape.cpp
 * \brief
 */

#include <gtest/gtest.h>
#include <iostream>
#include "../../../op_graph/scatter_nd_add_proto.h"
#include "infershape_test_util.h"
#include "ut_op_common.h"

class ScatterNdAddProto : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ScatterNdAddProto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ScatterNdAddProto Test TearDown" << std::endl; }
};

TEST_F(ScatterNdAddProto, scatter_nd_add_fp32_shape)
{
    ge::op::ScatterNdAdd op;
    op.UpdateInputDesc("var", create_desc({10, 20}, ge::DT_FLOAT));
    op.UpdateInputDesc("indices", create_desc({5, 2}, ge::DT_INT64));
    op.UpdateInputDesc("updates", create_desc({5, 20}, ge::DT_FLOAT));

    std::vector<int64_t> expectedValueShape = {10, 20};
    Runtime2TestParam param{};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    auto outputValue = op.GetOutputDesc("var");
    EXPECT_EQ(outputValue.GetShape().GetDims(), expectedValueShape);
}

TEST_F(ScatterNdAddProto, scatter_nd_add_fp16_shape)
{
    ge::op::ScatterNdAdd op;
    op.UpdateInputDesc("var", create_desc({32, 64}, ge::DT_FLOAT16));
    op.UpdateInputDesc("indices", create_desc({8, 2}, ge::DT_INT64));
    op.UpdateInputDesc("updates", create_desc({8, 64}, ge::DT_FLOAT16));

    std::vector<int64_t> expectedValueShape = {32, 64};
    Runtime2TestParam param{};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    auto outputValue = op.GetOutputDesc("var");
    EXPECT_EQ(outputValue.GetShape().GetDims(), expectedValueShape);
}

TEST_F(ScatterNdAddProto, scatter_nd_add_int32_shape)
{
    ge::op::ScatterNdAdd op;
    op.UpdateInputDesc("var", create_desc({100, 50}, ge::DT_INT32));
    op.UpdateInputDesc("indices", create_desc({20, 2}, ge::DT_INT32));
    op.UpdateInputDesc("updates", create_desc({20, 50}, ge::DT_INT32));

    std::vector<int64_t> expectedValueShape = {100, 50};
    Runtime2TestParam param{};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    auto outputValue = op.GetOutputDesc("var");
    EXPECT_EQ(outputValue.GetShape().GetDims(), expectedValueShape);
}

TEST_F(ScatterNdAddProto, scatter_nd_add_int64_shape)
{
    ge::op::ScatterNdAdd op;
    op.UpdateInputDesc("var", create_desc({5, 10, 15}, ge::DT_INT64));
    op.UpdateInputDesc("indices", create_desc({3, 3}, ge::DT_INT64));
    op.UpdateInputDesc("updates", create_desc({3, 15}, ge::DT_INT64));

    std::vector<int64_t> expectedValueShape = {5, 10, 15};
    Runtime2TestParam param{};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    auto outputValue = op.GetOutputDesc("var");
    EXPECT_EQ(outputValue.GetShape().GetDims(), expectedValueShape);
}

TEST_F(ScatterNdAddProto, scatter_nd_add_bool_shape)
{
    ge::op::ScatterNdAdd op;
    op.UpdateInputDesc("var", create_desc({7, 3}, ge::DT_BOOL));
    op.UpdateInputDesc("indices", create_desc({2, 2}, ge::DT_INT32));
    op.UpdateInputDesc("updates", create_desc({2, 3}, ge::DT_BOOL));

    std::vector<int64_t> expectedValueShape = {7, 3};
    Runtime2TestParam param{};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    auto outputValue = op.GetOutputDesc("var");
    EXPECT_EQ(outputValue.GetShape().GetDims(), expectedValueShape);
}

TEST_F(ScatterNdAddProto, scatter_nd_add_fp32_rank1_shape)
{
    ge::op::ScatterNdAdd op;
    op.UpdateInputDesc("var", create_desc({100}, ge::DT_FLOAT));
    op.UpdateInputDesc("indices", create_desc({10, 1}, ge::DT_INT64));
    op.UpdateInputDesc("updates", create_desc({10}, ge::DT_FLOAT));

    std::vector<int64_t> expectedValueShape = {100};
    Runtime2TestParam param{};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    auto outputValue = op.GetOutputDesc("var");
    EXPECT_EQ(outputValue.GetShape().GetDims(), expectedValueShape);
}

TEST_F(ScatterNdAddProto, scatter_nd_add_fp32_rank4_shape)
{
    ge::op::ScatterNdAdd op;
    op.UpdateInputDesc("var", create_desc({2, 4, 8, 16}, ge::DT_FLOAT));
    op.UpdateInputDesc("indices", create_desc({3, 4}, ge::DT_INT64));
    op.UpdateInputDesc("updates", create_desc({3, 16}, ge::DT_FLOAT));

    std::vector<int64_t> expectedValueShape = {2, 4, 8, 16};
    Runtime2TestParam param{};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    auto outputValue = op.GetOutputDesc("var");
    EXPECT_EQ(outputValue.GetShape().GetDims(), expectedValueShape);
}

TEST_F(ScatterNdAddProto, scatter_nd_add_bf16_shape)
{
    ge::op::ScatterNdAdd op;
    op.UpdateInputDesc("var", create_desc({10, 20}, ge::DT_BF16));
    op.UpdateInputDesc("indices", create_desc({5, 2}, ge::DT_INT64));
    op.UpdateInputDesc("updates", create_desc({5, 20}, ge::DT_BF16));

    std::vector<int64_t> expectedValueShape = {10, 20};
    Runtime2TestParam param{};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    auto outputValue = op.GetOutputDesc("var");
    EXPECT_EQ(outputValue.GetShape().GetDims(), expectedValueShape);
}

TEST_F(ScatterNdAddProto, scatter_nd_add_int8_shape)
{
    ge::op::ScatterNdAdd op;
    op.UpdateInputDesc("var", create_desc({10, 20}, ge::DT_INT8));
    op.UpdateInputDesc("indices", create_desc({5, 2}, ge::DT_INT64));
    op.UpdateInputDesc("updates", create_desc({5, 20}, ge::DT_INT8));

    std::vector<int64_t> expectedValueShape = {10, 20};
    Runtime2TestParam param{};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    auto outputValue = op.GetOutputDesc("var");
    EXPECT_EQ(outputValue.GetShape().GetDims(), expectedValueShape);
}

TEST_F(ScatterNdAddProto, scatter_nd_add_empty_shape)
{
    ge::op::ScatterNdAdd op;
    op.UpdateInputDesc("var", create_desc({0, 20}, ge::DT_FLOAT));
    op.UpdateInputDesc("indices", create_desc({0, 2}, ge::DT_INT64));
    op.UpdateInputDesc("updates", create_desc({0, 20}, ge::DT_FLOAT));

    std::vector<int64_t> expectedValueShape = {0, 20};
    Runtime2TestParam param{};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    auto outputValue = op.GetOutputDesc("var");
    EXPECT_EQ(outputValue.GetShape().GetDims(), expectedValueShape);
}

TEST_F(ScatterNdAddProto, scatter_nd_add_unknown_rank_shape)
{
    ge::op::ScatterNdAdd op;
    op.UpdateInputDesc("var", create_desc({-2}, ge::DT_FLOAT));
    op.UpdateInputDesc("indices", create_desc({5, 2}, ge::DT_INT64));
    op.UpdateInputDesc("updates", create_desc({5, 20}, ge::DT_FLOAT));

    Runtime2TestParam param{};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
}
