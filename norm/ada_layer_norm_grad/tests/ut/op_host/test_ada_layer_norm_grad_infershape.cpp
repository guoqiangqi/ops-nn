/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_test_util.h"
#include "log/log.h"
#include "../../../op_graph/ada_layer_norm_grad_proto.h"
#include "ut_op_common.h"
#include "ut_op_util.h"

class AdaLayerNormGradTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "AdaLayerNormGradTest SetUp" << std::endl;
    }
        static void TearDownTestCase()
    {
        std::cout << "AdaLayerNormGradTest TearDown" << std::endl;
    }
};

TEST_F(AdaLayerNormGradTest, ada_layer_norm_grad_infershape_test_0)
{
    using namespace ge;
    // input_y_dims_not_equal_input_var

    op::AdaLayerNormGrad op;

    op.UpdateInputDesc("dy", create_desc({2, 4, 6, 4}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({2, 4, 6, 4}, ge::DT_FLOAT16));
    op.UpdateInputDesc("rstd", create_desc({2, 4}, ge::DT_FLOAT16));
    op.UpdateInputDesc("mean", create_desc({2, 4}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scale", create_desc({2, 4, 4}, ge::DT_FLOAT16));
    op.UpdateInputDesc("shift", create_desc({2, 4, 1, 4}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({4}, ge::DT_FLOAT16));
    op.UpdateInputDesc("beta", create_desc({4}, ge::DT_FLOAT16));
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);


    auto output_pd_x_desc = op.GetOutputDesc(0);
    auto output_pd_scale_desc = op.GetOutputDesc(1);
    auto output_pd_shift_desc = op.GetOutputDesc(2);
    auto output_pd_gamma_desc = op.GetOutputDesc(3);
    auto output_pd_beta_desc = op.GetOutputDesc(4);
    std::vector<int64_t> expected_pd_x_shape = {2, 4, 6, 4};
    std::vector<int64_t> expected_pd_scale_shape = {2, 4, 4};
    std::vector<int64_t> expected_pd_shift_shape = {2, 4, 1, 4};
    std::vector<int64_t> expected_pd_gamma_shape = {4};
    std::vector<int64_t> expected_pd_beta_shape = {4};
    EXPECT_EQ(output_pd_x_desc.GetShape().GetDims(), expected_pd_x_shape);
    EXPECT_EQ(output_pd_scale_desc.GetShape().GetDims(), expected_pd_scale_shape);
    EXPECT_EQ(output_pd_shift_desc.GetShape().GetDims(), expected_pd_shift_shape);
    EXPECT_EQ(output_pd_gamma_desc.GetShape().GetDims(), expected_pd_gamma_shape);
    EXPECT_EQ(output_pd_beta_desc.GetShape().GetDims(), expected_pd_beta_shape);
}

TEST_F(AdaLayerNormGradTest, ada_layer_norm_grad_infershape_test_2)
{
    // params_equal_norm
    op.UpdateInputDesc("dy", create_desc({2, 4, 6, 4}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({2, 4, 6, 4}, ge::DT_FLOAT16));
    op.UpdateInputDesc("rstd", create_desc({2, 4, 6}, ge::DT_FLOAT16));
    op.UpdateInputDesc("mean", create_desc({2, 4, 6}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scale", create_desc({2, 4, 4}, ge::DT_FLOAT16));
    op.UpdateInputDesc("shift", create_desc({2, 4, 4}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({4}, ge::DT_FLOAT16));
    op.UpdateInputDesc("beta", create_desc({4}, ge::DT_FLOAT16));
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);


    auto output_pd_x_desc = op.GetOutputDesc(0);
    auto output_pd_scale_desc = op.GetOutputDesc(1);
    auto output_pd_shift_desc = op.GetOutputDesc(2);
    auto output_pd_gamma_desc = op.GetOutputDesc(3);
    auto output_pd_beta_desc = op.GetOutputDesc(4);
    std::vector<int64_t> expected_pd_x_shape = {2, 4, 6, 4};
    std::vector<int64_t> expected_pd_scale_shape = {2, 4, 4};
    std::vector<int64_t> expected_pd_shift_shape = {2, 4, 4};
    std::vector<int64_t> expected_pd_gamma_shape = {4};
    std::vector<int64_t> expected_pd_beta_shape = {4};
    EXPECT_EQ(output_pd_x_desc.GetShape().GetDims(), expected_pd_x_shape);
    EXPECT_EQ(output_pd_scale_desc.GetShape().GetDims(), expected_pd_scale_shape);
    EXPECT_EQ(output_pd_shift_desc.GetShape().GetDims(), expected_pd_shift_shape);
    EXPECT_EQ(output_pd_gamma_desc.GetShape().GetDims(), expected_pd_gamma_shape);
    EXPECT_EQ(output_pd_beta_desc.GetShape().GetDims(), expected_pd_beta_shape);
}

TEST_F(AdaLayerNormGradTest, ada_layer_norm_grad_infershape_test_4)
{
    // scale shape error
    op.UpdateInputDesc("dy", create_desc({2, 4, 6, 4}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({2, 4, 6, 4}, ge::DT_FLOAT16));
    op.UpdateInputDesc("rstd", create_desc({2, 4, 6}, ge::DT_FLOAT16));
    op.UpdateInputDesc("mean", create_desc({2, 4, 6}, ge::DT_FLOAT16));
    op.UpdateInputDesc("scale", create_desc({2, 4, 6, 4}, ge::DT_FLOAT16));
    op.UpdateInputDesc("shift", create_desc({2, 4, 4}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({4}, ge::DT_FLOAT16));
    op.UpdateInputDesc("beta", create_desc({4}, ge::DT_FLOAT16));
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);


    auto output_pd_x_desc = op.GetOutputDesc(0);
    auto output_pd_scale_desc = op.GetOutputDesc(1);
    auto output_pd_shift_desc = op.GetOutputDesc(2);
    auto output_pd_gamma_desc = op.GetOutputDesc(3);
    auto output_pd_beta_desc = op.GetOutputDesc(4);
    std::vector<int64_t> expected_pd_x_shape = {2, 4, 6, 4};
    std::vector<int64_t> expected_pd_scale_shape = {2, 4, 6, 4};
    std::vector<int64_t> expected_pd_shift_shape = {2, 4, 4};
    std::vector<int64_t> expected_pd_gamma_shape = {4};
    std::vector<int64_t> expected_pd_beta_shape = {4};
    EXPECT_EQ(output_pd_x_desc.GetShape().GetDims(), expected_pd_x_shape);
    EXPECT_EQ(output_pd_scale_desc.GetShape().GetDims(), expected_pd_scale_shape);
    EXPECT_EQ(output_pd_shift_desc.GetShape().GetDims(), expected_pd_shift_shape);
    EXPECT_EQ(output_pd_gamma_desc.GetShape().GetDims(), expected_pd_gamma_shape);
    EXPECT_EQ(output_pd_beta_desc.GetShape().GetDims(), expected_pd_beta_shape);
}