/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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
#include "../../../op_graph/instance_norm_proto.h"
#include "log/log.h"
#include "ut_op_common.h"
#include "ut_op_util.h"

class InstanceNormInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "InstanceNormInfershapeTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "InstanceNormInfershapeTest TearDown" << std::endl;
    }
};

TEST_F(InstanceNormInfershapeTest, instance_norm_infer_shape_float_nchw)
{
    using namespace ge;
    // input x info
    auto input_x_shape = vector<int64_t>({1, 64, 128, 128});
    std::vector<std::pair<int64_t, int64_t>> shape_range_x = {{1, 1}, {64, 64}, {128, 128}, {128, 128}};
    auto input_x_dtype = DT_FLOAT;
    // input gamma info
    auto input_gamma_shape = vector<int64_t>({64});
    std::vector<std::pair<int64_t, int64_t>> shape_range_gamma = {{64, 64}};
    auto input_gamma_dtype = DT_FLOAT;

    std::vector<int64_t> expected_output_y_shape = input_x_shape;
    std::vector<int64_t> expected_output_mean_shape = vector<int64_t>({1, 64, 1, 1});

    auto test_op = op::InstanceNorm("InstanceNorm");
    TENSOR_INPUT_WITH_SHAPE(test_op, x, input_x_shape, input_x_dtype, FORMAT_NCHW, shape_range_x);
    TENSOR_INPUT_WITH_SHAPE(test_op, gamma, input_gamma_shape, input_gamma_dtype, FORMAT_ND, shape_range_gamma);
    TENSOR_INPUT_WITH_SHAPE(test_op, beta, input_gamma_shape, input_gamma_dtype, FORMAT_ND, shape_range_gamma);

    EXPECT_EQ(InferShapeTest(test_op), ge::GRAPH_SUCCESS);
    auto output_y_desc = test_op.GetOutputDesc(0);
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_output_y_shape);
    auto output_mean_desc = test_op.GetOutputDesc(1);
    EXPECT_EQ(output_mean_desc.GetShape().GetDims(), expected_output_mean_shape);
    auto output_var_desc = test_op.GetOutputDesc(1);
    EXPECT_EQ(output_var_desc.GetShape().GetDims(), expected_output_mean_shape);
}
