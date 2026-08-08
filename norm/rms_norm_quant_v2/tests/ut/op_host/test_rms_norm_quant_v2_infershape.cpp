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
#include "infershape_test_util.h"
#include "../../../op_graph/rms_norm_quant_v2_proto.h"
#include "log/log.h"
#include "ut_op_common.h"
#include "ut_op_util.h"

class RmsNormQuantV2 : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "RmsNormQuantV2 Proto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "RmsNormQuantV2 Proto Test TearDown" << std::endl; }
};

TEST_F(RmsNormQuantV2, RmsNormQuantV2_infershape_case_0)
{
    ge::op::RmsNormQuantV2 op;
    op.UpdateInputDesc("x", create_desc({4, 1, 8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scales1", create_desc({8}, ge::DT_FLOAT));
    op.UpdateInputDesc("scales2", create_desc({8}, ge::DT_FLOAT));
    op.UpdateInputDesc("zero_points1", create_desc({8}, ge::DT_INT32));
    op.UpdateInputDesc("zero_points2", create_desc({8}, ge::DT_INT32));
    //   op.SetAttr("epsilon", 0.1);
    //   Runtime2TestParam param{{"epsilon"},{},{}};
    //   EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_y1_desc = op.GetOutputDesc(0);
    auto output_y2_desc = op.GetOutputDesc(1);
    auto output_x_desc = op.GetOutputDesc(2);
    std::vector<int64_t> expected_y_shape = {4, 1, 8};
    std::vector<int64_t> expected_x_shape = {4, 1, 8};
    EXPECT_EQ(output_y1_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_y2_desc.GetShape().GetDims(), expected_y_shape);
}

TEST_F(RmsNormQuantV2, RmsNormQuantV2_infershape_case_1)
{
    ge::op::RmsNormQuantV2 op;
    op.UpdateInputDesc("x", create_desc({4, 1, 16}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({16}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scales1", create_desc({16}, ge::DT_FLOAT));
    op.UpdateInputDesc("scales2", create_desc({16}, ge::DT_FLOAT));
    op.UpdateInputDesc("zero_points1", create_desc({16}, ge::DT_INT32));
    op.UpdateInputDesc("zero_points2", create_desc({16}, ge::DT_INT32));
    //   op.SetAttr("epsilon", 0.1);
    //   Runtime2TestParam param{{"epsilon"},{},{}};
    //   EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_y1_desc = op.GetOutputDesc(0);
    auto output_y2_desc = op.GetOutputDesc(1);
    auto output_x_desc = op.GetOutputDesc(2);
    std::vector<int64_t> expected_y_shape = {4, 1, 16};
    std::vector<int64_t> expected_x_shape = {4, 1, 16};
    EXPECT_EQ(output_y1_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_y2_desc.GetShape().GetDims(), expected_y_shape);
}

TEST_F(RmsNormQuantV2, RmsNormQuantV2_infershape_case_2)
{
    ge::op::RmsNormQuantV2 op;
    op.UpdateInputDesc("x", create_desc({16, 1, 16}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({16}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scales1", create_desc({16}, ge::DT_FLOAT));
    op.UpdateInputDesc("scales2", create_desc({16}, ge::DT_FLOAT));
    op.UpdateInputDesc("zero_points1", create_desc({16}, ge::DT_INT32));
    op.UpdateInputDesc("zero_points2", create_desc({16}, ge::DT_INT32));
    //   op.SetAttr("epsilon", 0.1);
    //   Runtime2TestParam param{{"epsilon"},{},{}};
    //   EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_y1_desc = op.GetOutputDesc(0);
    auto output_y2_desc = op.GetOutputDesc(1);
    auto output_x_desc = op.GetOutputDesc(2);
    std::vector<int64_t> expected_y_shape = {16, 1, 16};
    std::vector<int64_t> expected_x_shape = {16, 1, 16};
    EXPECT_EQ(output_y1_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_y2_desc.GetShape().GetDims(), expected_y_shape);
}

TEST_F(RmsNormQuantV2, RmsNormQuantV2_infershape_case_3)
{
    ge::op::RmsNormQuantV2 op;
    op.UpdateInputDesc("x", create_desc({4, 32, 1, 16}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({16}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scales1", create_desc({16}, ge::DT_FLOAT));
    op.UpdateInputDesc("scales2", create_desc({16}, ge::DT_FLOAT));
    op.UpdateInputDesc("zero_points1", create_desc({16}, ge::DT_INT32));
    op.UpdateInputDesc("zero_points2", create_desc({16}, ge::DT_INT32));
    //   op.SetAttr("epsilon", 0.1);
    //   Runtime2TestParam param{{"epsilon"},{},{}};
    //   EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_y1_desc = op.GetOutputDesc(0);
    auto output_y2_desc = op.GetOutputDesc(1);
    auto output_x_desc = op.GetOutputDesc(2);
    std::vector<int64_t> expected_y_shape = {4, 32, 1, 16};
    std::vector<int64_t> expected_x_shape = {4, 32, 1, 16};
    EXPECT_EQ(output_y1_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_y2_desc.GetShape().GetDims(), expected_y_shape);
}

TEST_F(RmsNormQuantV2, InferShape_int4_odd_x_last_dim_rejected)
{
    ge::op::RmsNormQuantV2 op;
    op.UpdateInputDesc("x", create_desc({4, 127}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({127}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scales1", create_desc({127}, ge::DT_FLOAT));
    op.SetAttr("epsilon", static_cast<float>(1e-6));
    op.SetAttr("div_mode", true);
    op.SetAttr("dst_type", static_cast<int64_t>(ge::DT_INT4));
    Runtime2TestParam param{{"epsilon", "div_mode", "dst_type"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_FAILED);
}

TEST_F(RmsNormQuantV2, InferShape_int4_odd_gamma_last_dim_rejected)
{
    ge::op::RmsNormQuantV2 op;
    op.UpdateInputDesc("x", create_desc({4, 128}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({127}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scales1", create_desc({128}, ge::DT_FLOAT));
    op.SetAttr("epsilon", static_cast<float>(1e-6));
    op.SetAttr("div_mode", true);
    op.SetAttr("dst_type", static_cast<int64_t>(ge::DT_INT4));
    Runtime2TestParam param{{"epsilon", "div_mode", "dst_type"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_FAILED);
}

// scalar 输入在 tiling 中会被 EnsureNotScalar 归一成 {1}，逻辑末维为奇数，INT4 打包路径必须拒绝
TEST_F(RmsNormQuantV2, InferShape_int4_scalar_x_rejected)
{
    ge::op::RmsNormQuantV2 op;
    op.UpdateInputDesc("x", create_desc({}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scales1", create_desc({}, ge::DT_FLOAT));
    op.SetAttr("epsilon", static_cast<float>(1e-6));
    op.SetAttr("div_mode", true);
    op.SetAttr("dst_type", static_cast<int64_t>(ge::DT_INT4));
    Runtime2TestParam param{{"epsilon", "div_mode", "dst_type"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_FAILED);
}

// 非 INT4 输出时 scalar 仍然合法，确认上面的拒绝没有误伤
TEST_F(RmsNormQuantV2, InferShape_int8_scalar_accepted)
{
    ge::op::RmsNormQuantV2 op;
    op.UpdateInputDesc("x", create_desc({}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scales1", create_desc({}, ge::DT_FLOAT));
    op.SetAttr("epsilon", static_cast<float>(1e-6));
    op.SetAttr("div_mode", true);
    op.SetAttr("dst_type", static_cast<int64_t>(ge::DT_INT8));
    Runtime2TestParam param{{"epsilon", "div_mode", "dst_type"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
}

TEST_F(RmsNormQuantV2, InferShape_int4_odd_beta_last_dim_rejected)
{
    ge::op::RmsNormQuantV2 op;
    op.UpdateInputDesc("x", create_desc({4, 128}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({128}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scales1", create_desc({128}, ge::DT_FLOAT));
    op.UpdateInputDesc("beta", create_desc({127}, ge::DT_FLOAT16));
    op.SetAttr("epsilon", static_cast<float>(1e-6));
    op.SetAttr("div_mode", true);
    op.SetAttr("dst_type", static_cast<int64_t>(ge::DT_INT4));
    Runtime2TestParam param{{"epsilon", "div_mode", "dst_type"}, {}, {1, 1, 1, 0, 0, 0, 1}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_FAILED);
}

TEST_F(RmsNormQuantV2, RmsNormQuantV2_infershape_case_4)
{
    ge::op::RmsNormQuantV2 op;
    op.UpdateInputDesc("x", create_desc({4, 64, 16}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({16}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scales1", create_desc({16}, ge::DT_FLOAT));
    op.UpdateInputDesc("scales2", create_desc({16}, ge::DT_FLOAT));
    op.UpdateInputDesc("zero_points1", create_desc({16}, ge::DT_INT32));
    op.UpdateInputDesc("zero_points2", create_desc({16}, ge::DT_INT32));
    //   op.SetAttr("epsilon", 0.1);
    //   Runtime2TestParam param{{"epsilon"},{},{}};
    //   EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_y1_desc = op.GetOutputDesc(0);
    auto output_y2_desc = op.GetOutputDesc(1);
    auto output_x_desc = op.GetOutputDesc(2);
    std::vector<int64_t> expected_y_shape = {4, 64, 16};
    std::vector<int64_t> expected_x_shape = {4, 64, 16};
    EXPECT_EQ(output_y1_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_y2_desc.GetShape().GetDims(), expected_y_shape);
}
