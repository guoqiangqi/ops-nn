/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "log/log.h"
#include "../../../op_graph/swiglu_group_quant_grad_proto.h"

namespace {
const Runtime2TestParam kBasicParam{{"clamp_limit"}, {}, {1, 1, 0, 0, 0}};
const Runtime2TestParam kFullParam{{"clamp_limit"}, {}, {1, 1, 1, 1, 1}};
} // namespace

class SwigluGroupQuantGradInferShapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SwigluGroupQuantGradInferShapeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SwigluGroupQuantGradInferShapeTest TearDown" << std::endl; }
};

TEST_F(SwigluGroupQuantGradInferShapeTest, infer_shape_basic)
{
    ge::op::SwigluGroupQuantGrad op;
    op.UpdateInputDesc("grad_y", create_desc({128, 512}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({128, 1024}, ge::DT_FLOAT16));

    EXPECT_EQ(InferShapeTest(op, kBasicParam), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), std::vector<int64_t>({128, 1024}));
}

TEST_F(SwigluGroupQuantGradInferShapeTest, infer_shape_with_all_inputs)
{
    ge::op::SwigluGroupQuantGrad op;
    op.UpdateInputDesc("grad_y", create_desc({64, 512}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({64, 1024}, ge::DT_FLOAT16));
    op.UpdateInputDesc("weight", create_desc({64}, ge::DT_FLOAT));
    op.UpdateInputDesc("y_origin", create_desc({64, 512}, ge::DT_FLOAT16));
    op.UpdateInputDesc("group_index", create_desc({8}, ge::DT_INT64));

    EXPECT_EQ(InferShapeTest(op, kFullParam), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), std::vector<int64_t>({64, 1024}));
    EXPECT_EQ(op.GetOutputDesc(1).GetShape().GetDims(), std::vector<int64_t>({64}));
}

TEST_F(SwigluGroupQuantGradInferShapeTest, infer_shape_unknown_last_dim)
{
    ge::op::SwigluGroupQuantGrad op;
    op.UpdateInputDesc("grad_y", create_desc({4, 64, -1}, ge::DT_BF16));
    op.UpdateInputDesc("x", create_desc({4, 64, -1}, ge::DT_BF16));

    EXPECT_EQ(InferShapeTest(op, kBasicParam), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), std::vector<int64_t>({4, 64, -1}));
}

TEST_F(SwigluGroupQuantGradInferShapeTest, infer_shape_unknown_last_dim_with_all_inputs)
{
    ge::op::SwigluGroupQuantGrad op;
    op.UpdateInputDesc("grad_y", create_desc({4, 64, -1}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({4, 64, -1}, ge::DT_FLOAT16));
    op.UpdateInputDesc("weight", create_desc({4, -1}, ge::DT_FLOAT));
    op.UpdateInputDesc("y_origin", create_desc({4, 64, -1}, ge::DT_FLOAT16));
    op.UpdateInputDesc("group_index", create_desc({-1}, ge::DT_INT64));

    EXPECT_EQ(InferShapeTest(op, kFullParam), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), std::vector<int64_t>({4, 64, -1}));
    EXPECT_EQ(op.GetOutputDesc(1).GetShape().GetDims(), std::vector<int64_t>({4, -1}));
}

TEST_F(SwigluGroupQuantGradInferShapeTest, infer_shape_unknown_leading_dim)
{
    ge::op::SwigluGroupQuantGrad op;
    op.UpdateInputDesc("grad_y", create_desc({-1, 512}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({-1, 1024}, ge::DT_FLOAT16));

    EXPECT_EQ(InferShapeTest(op, kBasicParam), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), std::vector<int64_t>({-1, 1024}));
}

TEST_F(SwigluGroupQuantGradInferShapeTest, infer_shape_all_dims_unknown)
{
    ge::op::SwigluGroupQuantGrad op;
    op.UpdateInputDesc("grad_y", create_desc({-1, -1}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({-1, -1}, ge::DT_FLOAT16));

    EXPECT_EQ(InferShapeTest(op, kBasicParam), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), std::vector<int64_t>({-1, -1}));
}

TEST_F(SwigluGroupQuantGradInferShapeTest, infer_shape_unknown_rank)
{
    ge::op::SwigluGroupQuantGrad op;
    op.UpdateInputDesc("grad_y", create_desc({-2}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({-2}, ge::DT_FLOAT16));

    EXPECT_EQ(InferShapeTest(op, kBasicParam), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), std::vector<int64_t>({-2}));
}

TEST_F(SwigluGroupQuantGradInferShapeTest, infer_shape_unknown_rank_with_all_inputs)
{
    ge::op::SwigluGroupQuantGrad op;
    op.UpdateInputDesc("grad_y", create_desc({-2}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({-2}, ge::DT_FLOAT16));
    op.UpdateInputDesc("weight", create_desc({-2}, ge::DT_FLOAT));
    op.UpdateInputDesc("y_origin", create_desc({-2}, ge::DT_FLOAT16));
    op.UpdateInputDesc("group_index", create_desc({-2}, ge::DT_INT64));

    EXPECT_EQ(InferShapeTest(op, kFullParam), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), std::vector<int64_t>({-2}));
    EXPECT_EQ(op.GetOutputDesc(1).GetShape().GetDims(), std::vector<int64_t>({-2}));
}

TEST_F(SwigluGroupQuantGradInferShapeTest, infer_shape_error_x_last_dim_not_even)
{
    ge::op::SwigluGroupQuantGrad op;
    op.UpdateInputDesc("grad_y", create_desc({4, 64}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({4, 127}, ge::DT_FLOAT16));

    EXPECT_EQ(InferShapeTest(op, kBasicParam), ge::GRAPH_FAILED);
}

TEST_F(SwigluGroupQuantGradInferShapeTest, infer_shape_error_grad_y_last_dim_not_half)
{
    ge::op::SwigluGroupQuantGrad op;
    op.UpdateInputDesc("grad_y", create_desc({4, 100}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({4, 256}, ge::DT_FLOAT16));

    EXPECT_EQ(InferShapeTest(op, kBasicParam), ge::GRAPH_FAILED);
}

TEST_F(SwigluGroupQuantGradInferShapeTest, infer_shape_error_leading_dim_mismatch)
{
    ge::op::SwigluGroupQuantGrad op;
    op.UpdateInputDesc("grad_y", create_desc({4, 512}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({8, 1024}, ge::DT_FLOAT16));

    EXPECT_EQ(InferShapeTest(op, kBasicParam), ge::GRAPH_FAILED);
}

TEST_F(SwigluGroupQuantGradInferShapeTest, infer_shape_error_weight_size_mismatch)
{
    ge::op::SwigluGroupQuantGrad op;
    op.UpdateInputDesc("grad_y", create_desc({64, 512}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({64, 1024}, ge::DT_FLOAT16));
    op.UpdateInputDesc("weight", create_desc({32}, ge::DT_FLOAT));
    op.UpdateInputDesc("y_origin", create_desc({64, 512}, ge::DT_FLOAT16));
    op.UpdateInputDesc("group_index", create_desc({8}, ge::DT_INT64));

    EXPECT_EQ(InferShapeTest(op, kFullParam), ge::GRAPH_FAILED);
}

TEST_F(SwigluGroupQuantGradInferShapeTest, infer_shape_error_y_origin_shape_mismatch)
{
    ge::op::SwigluGroupQuantGrad op;
    op.UpdateInputDesc("grad_y", create_desc({64, 512}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({64, 1024}, ge::DT_FLOAT16));
    op.UpdateInputDesc("weight", create_desc({64}, ge::DT_FLOAT));
    op.UpdateInputDesc("y_origin", create_desc({64, 256}, ge::DT_FLOAT16));
    op.UpdateInputDesc("group_index", create_desc({8}, ge::DT_INT64));

    EXPECT_EQ(InferShapeTest(op, kFullParam), ge::GRAPH_FAILED);
}

TEST_F(SwigluGroupQuantGradInferShapeTest, infer_shape_error_group_index_not_1d)
{
    ge::op::SwigluGroupQuantGrad op;
    op.UpdateInputDesc("grad_y", create_desc({64, 512}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({64, 1024}, ge::DT_FLOAT16));
    op.UpdateInputDesc("weight", create_desc({64}, ge::DT_FLOAT));
    op.UpdateInputDesc("y_origin", create_desc({64, 512}, ge::DT_FLOAT16));
    op.UpdateInputDesc("group_index", create_desc({2, 8}, ge::DT_INT64));

    EXPECT_EQ(InferShapeTest(op, kFullParam), ge::GRAPH_FAILED);
}

TEST_F(SwigluGroupQuantGradInferShapeTest, infer_dtype_basic)
{
    ge::op::SwigluGroupQuantGrad op;
    op.UpdateInputDesc("grad_y", create_desc({128, 512}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({128, 1024}, ge::DT_FLOAT16));

    EXPECT_EQ(InferDataTypeTest(op, kBasicParam), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(0).GetDataType(), ge::DT_FLOAT16);
}

TEST_F(SwigluGroupQuantGradInferShapeTest, infer_dtype_with_weight)
{
    ge::op::SwigluGroupQuantGrad op;
    op.UpdateInputDesc("grad_y", create_desc({64, 512}, ge::DT_BF16));
    op.UpdateInputDesc("x", create_desc({64, 1024}, ge::DT_BF16));
    op.UpdateInputDesc("weight", create_desc({64}, ge::DT_FLOAT));
    op.UpdateInputDesc("y_origin", create_desc({64, 512}, ge::DT_BF16));
    op.UpdateInputDesc("group_index", create_desc({8}, ge::DT_INT64));

    EXPECT_EQ(InferDataTypeTest(op, kFullParam), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(0).GetDataType(), ge::DT_BF16);
    EXPECT_EQ(op.GetOutputDesc(1).GetDataType(), ge::DT_FLOAT);
}

TEST_F(SwigluGroupQuantGradInferShapeTest, infer_dtype_error_grad_y_x_mismatch)
{
    ge::op::SwigluGroupQuantGrad op;
    op.UpdateInputDesc("grad_y", create_desc({128, 512}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({128, 1024}, ge::DT_BF16));

    EXPECT_EQ(InferDataTypeTest(op, kBasicParam), ge::GRAPH_FAILED);
}

TEST_F(SwigluGroupQuantGradInferShapeTest, infer_dtype_error_y_origin_mismatch)
{
    ge::op::SwigluGroupQuantGrad op;
    op.UpdateInputDesc("grad_y", create_desc({64, 512}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({64, 1024}, ge::DT_FLOAT16));
    op.UpdateInputDesc("weight", create_desc({64}, ge::DT_FLOAT));
    op.UpdateInputDesc("y_origin", create_desc({64, 512}, ge::DT_FLOAT));
    op.UpdateInputDesc("group_index", create_desc({8}, ge::DT_INT64));

    EXPECT_EQ(InferDataTypeTest(op, kFullParam), ge::GRAPH_FAILED);
}
