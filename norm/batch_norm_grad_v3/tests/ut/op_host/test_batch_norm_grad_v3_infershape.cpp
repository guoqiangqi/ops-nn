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
#include "../../../op_graph/batch_norm_grad_v3_proto.h"
#include "log/log.h"
#include "ut_op_common.h"
#include "ut_op_util.h"

class BatchNormGradV3Test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "BatchNormGradV3 SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "BatchNormGradV3 TearDown" << std::endl; }
};

// REG_OP(Data).INPUT(x, TensorType::ALL()).OUTPUT().ATTR().OP_END_FACTORY_REG()

TEST_F(BatchNormGradV3Test, batchnorm_infer_shape_nchw)
{
    using namespace ge;
    // input x info
    auto input_x_shape = vector<int64_t>({1, 64, 128, 128});
    std::vector<std::pair<int64_t, int64_t>> shape_range_x = {{1, 1}, {64, 64}, {128, 128}, {128, 128}};
    auto input_x_dtype = DT_FLOAT;
    // input weight info
    auto input_weight_shape = vector<int64_t>({64});
    std::vector<std::pair<int64_t, int64_t>> shape_range_weight = {{64, 64}};
    auto input_weight_dtype = DT_FLOAT;

    std::vector<int64_t> expected_output_shape = input_x_shape;
    std::vector<int64_t> expected_output1_shape = input_weight_shape;

    auto test_op = op::BatchNormGradV3("BatchNormGradV3");
    TENSOR_INPUT_WITH_SHAPE(test_op, dy, input_x_shape, input_x_dtype, FORMAT_NCHW, shape_range_x);
    TENSOR_INPUT_WITH_SHAPE(test_op, x, input_x_shape, input_x_dtype, FORMAT_NCHW, shape_range_x);
    TENSOR_INPUT_WITH_SHAPE(test_op, weight, input_weight_shape, input_weight_dtype, FORMAT_ND, shape_range_weight);
    TENSOR_INPUT_WITH_SHAPE(test_op, running_mean, input_weight_shape, input_weight_dtype, FORMAT_ND,
                            shape_range_weight);
    TENSOR_INPUT_WITH_SHAPE(test_op, running_var, input_weight_shape, input_weight_dtype, FORMAT_ND,
                            shape_range_weight);
    TENSOR_INPUT_WITH_SHAPE(test_op, save_mean, input_weight_shape, input_weight_dtype, FORMAT_ND, shape_range_weight);
    TENSOR_INPUT_WITH_SHAPE(test_op, save_rstd, input_weight_shape, input_weight_dtype, FORMAT_ND, shape_range_weight);

    EXPECT_EQ(InferShapeTest(test_op), ge::GRAPH_SUCCESS);
    auto output0_desc = test_op.GetOutputDesc(0);
    EXPECT_EQ(output0_desc.GetShape().GetDims(), expected_output_shape);
    auto output1_desc = test_op.GetOutputDesc(1);
    EXPECT_EQ(output1_desc.GetShape().GetDims(), expected_output1_shape);
    auto output2_desc = test_op.GetOutputDesc(2);
    EXPECT_EQ(output2_desc.GetShape().GetDims(), expected_output1_shape);
}

TEST_F(BatchNormGradV3Test, batchnorm_infer_shape_ncdhw)
{
    using namespace ge;
    // input x info
    auto input_x_shape = vector<int64_t>({1, 64, 64, 128, 128});
    std::vector<std::pair<int64_t, int64_t>> shape_range_x = {{1, 1}, {64, 64}, {64, 64}, {128, 128}, {128, 128}};
    auto input_x_dtype = DT_FLOAT;
    // input weight info
    auto input_weight_shape = vector<int64_t>({64});
    std::vector<std::pair<int64_t, int64_t>> shape_range_weight = {{64, 64}};
    auto input_weight_dtype = DT_FLOAT;

    std::vector<int64_t> expected_output_shape = input_x_shape;
    std::vector<int64_t> expected_output1_shape = input_weight_shape;

    auto test_op = op::BatchNormGradV3("BatchNormGradV3");
    TENSOR_INPUT_WITH_SHAPE(test_op, dy, input_x_shape, input_x_dtype, FORMAT_NCDHW, shape_range_x);
    TENSOR_INPUT_WITH_SHAPE(test_op, x, input_x_shape, input_x_dtype, FORMAT_NCDHW, shape_range_x);
    TENSOR_INPUT_WITH_SHAPE(test_op, weight, input_weight_shape, input_weight_dtype, FORMAT_ND, shape_range_weight);
    TENSOR_INPUT_WITH_SHAPE(test_op, running_mean, input_weight_shape, input_weight_dtype, FORMAT_ND,
                            shape_range_weight);
    TENSOR_INPUT_WITH_SHAPE(test_op, running_var, input_weight_shape, input_weight_dtype, FORMAT_ND,
                            shape_range_weight);
    TENSOR_INPUT_WITH_SHAPE(test_op, save_mean, input_weight_shape, input_weight_dtype, FORMAT_ND, shape_range_weight);
    TENSOR_INPUT_WITH_SHAPE(test_op, save_rstd, input_weight_shape, input_weight_dtype, FORMAT_ND, shape_range_weight);

    EXPECT_EQ(InferShapeTest(test_op), ge::GRAPH_SUCCESS);
    auto output0_desc = test_op.GetOutputDesc(0);
    EXPECT_EQ(output0_desc.GetShape().GetDims(), expected_output_shape);
    auto output1_desc = test_op.GetOutputDesc(1);
    EXPECT_EQ(output1_desc.GetShape().GetDims(), expected_output1_shape);
    auto output2_desc = test_op.GetOutputDesc(2);
    EXPECT_EQ(output2_desc.GetShape().GetDims(), expected_output1_shape);
}

TEST_F(BatchNormGradV3Test, batchnorm_infer_shape_nhwc)
{
    using namespace ge;
    // input x info
    auto input_x_shape = vector<int64_t>({1, 64, 128, 128});
    std::vector<std::pair<int64_t, int64_t>> shape_range_x = {{1, 1}, {64, 64}, {128, 128}, {128, 128}};
    auto input_x_dtype = DT_FLOAT;
    // input weight info
    auto input_weight_shape = vector<int64_t>({128});
    std::vector<std::pair<int64_t, int64_t>> shape_range_weight = {{128, 128}};
    auto input_weight_dtype = DT_FLOAT;

    std::vector<int64_t> expected_output_shape = input_x_shape;
    std::vector<int64_t> expected_output1_shape = input_weight_shape;

    auto test_op = op::BatchNormGradV3("BatchNormGradV3");
    TENSOR_INPUT_WITH_SHAPE(test_op, dy, input_x_shape, input_x_dtype, FORMAT_NHWC, shape_range_x);
    TENSOR_INPUT_WITH_SHAPE(test_op, x, input_x_shape, input_x_dtype, FORMAT_NHWC, shape_range_x);
    TENSOR_INPUT_WITH_SHAPE(test_op, weight, input_weight_shape, input_weight_dtype, FORMAT_ND, shape_range_weight);
    TENSOR_INPUT_WITH_SHAPE(test_op, running_mean, input_weight_shape, input_weight_dtype, FORMAT_ND,
                            shape_range_weight);
    TENSOR_INPUT_WITH_SHAPE(test_op, running_var, input_weight_shape, input_weight_dtype, FORMAT_ND,
                            shape_range_weight);
    TENSOR_INPUT_WITH_SHAPE(test_op, save_mean, input_weight_shape, input_weight_dtype, FORMAT_ND, shape_range_weight);
    TENSOR_INPUT_WITH_SHAPE(test_op, save_rstd, input_weight_shape, input_weight_dtype, FORMAT_ND, shape_range_weight);

    EXPECT_EQ(InferShapeTest(test_op), ge::GRAPH_SUCCESS);
    auto output0_desc = test_op.GetOutputDesc(0);
    EXPECT_EQ(output0_desc.GetShape().GetDims(), expected_output_shape);
    auto output1_desc = test_op.GetOutputDesc(1);
    EXPECT_EQ(output1_desc.GetShape().GetDims(), expected_output1_shape);
    auto output2_desc = test_op.GetOutputDesc(2);
    EXPECT_EQ(output2_desc.GetShape().GetDims(), expected_output1_shape);
}

TEST_F(BatchNormGradV3Test, batchnorm_infer_shape_ndhwc)
{
    using namespace ge;
    // input x info
    auto input_x_shape = vector<int64_t>({1, 64, 64, 128, 128});
    std::vector<std::pair<int64_t, int64_t>> shape_range_x = {{1, 1}, {64, 64}, {64, 64}, {128, 128}, {128, 128}};
    auto input_x_dtype = DT_FLOAT;
    // input weight info
    auto input_weight_shape = vector<int64_t>({128});
    std::vector<std::pair<int64_t, int64_t>> shape_range_weight = {{128, 128}};
    auto input_weight_dtype = DT_FLOAT;

    std::vector<int64_t> expected_output_shape = input_x_shape;
    std::vector<int64_t> expected_output1_shape = input_weight_shape;

    auto test_op = op::BatchNormGradV3("BatchNormGradV3");
    TENSOR_INPUT_WITH_SHAPE(test_op, dy, input_x_shape, input_x_dtype, FORMAT_NDHWC, shape_range_x);
    TENSOR_INPUT_WITH_SHAPE(test_op, x, input_x_shape, input_x_dtype, FORMAT_NDHWC, shape_range_x);
    TENSOR_INPUT_WITH_SHAPE(test_op, weight, input_weight_shape, input_weight_dtype, FORMAT_ND, shape_range_weight);
    TENSOR_INPUT_WITH_SHAPE(test_op, running_mean, input_weight_shape, input_weight_dtype, FORMAT_ND,
                            shape_range_weight);
    TENSOR_INPUT_WITH_SHAPE(test_op, running_var, input_weight_shape, input_weight_dtype, FORMAT_ND,
                            shape_range_weight);
    TENSOR_INPUT_WITH_SHAPE(test_op, save_mean, input_weight_shape, input_weight_dtype, FORMAT_ND, shape_range_weight);
    TENSOR_INPUT_WITH_SHAPE(test_op, save_rstd, input_weight_shape, input_weight_dtype, FORMAT_ND, shape_range_weight);

    EXPECT_EQ(InferShapeTest(test_op), ge::GRAPH_SUCCESS);
    auto output0_desc = test_op.GetOutputDesc(0);
    EXPECT_EQ(output0_desc.GetShape().GetDims(), expected_output_shape);
    auto output1_desc = test_op.GetOutputDesc(1);
    EXPECT_EQ(output1_desc.GetShape().GetDims(), expected_output1_shape);
    auto output2_desc = test_op.GetOutputDesc(2);
    EXPECT_EQ(output2_desc.GetShape().GetDims(), expected_output1_shape);
}

TEST_F(BatchNormGradV3Test, batchnorm_infer_shape_validates_known_gradient_shapes)
{
    using namespace ge;
    struct ShapeCase {
        const char* name;
        Format format;
        std::vector<int64_t> dyShape;
        std::vector<int64_t> weightShape;
        graphStatus expected;
    };
    const ShapeCase cases[] = {
        {"nchw_rank_3_deferred_to_tiling", FORMAT_NCHW, {1, 3, 4}, {2}, GRAPH_SUCCESS},
        {"nchw_rank_9_deferred_to_tiling", FORMAT_NCHW, {1, 3, 4, 4, 1, 1, 1, 1, 1}, {2}, GRAPH_SUCCESS},
        {"weight_rank_2", FORMAT_NCHW, {1, 3, 4, 4}, {1, 3}, GRAPH_FAILED},
        {"nchw_channel_mismatch", FORMAT_NCHW, {1, 3, 4, 4}, {2}, GRAPH_FAILED},
        {"nhwc_channel_mismatch", FORMAT_NHWC, {1, 4, 4, 3}, {4}, GRAPH_FAILED},
        {"unknown_dy_rank", FORMAT_NCHW, {-2}, {3}, GRAPH_SUCCESS},
        {"unknown_weight_rank", FORMAT_NCHW, {1, 3, 4, 4}, {-2}, GRAPH_SUCCESS},
        {"unknown_channel", FORMAT_NHWC, {1, 4, 4, -1}, {3}, GRAPH_SUCCESS},
        {"unknown_weight_length", FORMAT_NCHW, {1, 3, 4, 4}, {-1}, GRAPH_SUCCESS},
        {"known_channel_with_dynamic_batch", FORMAT_NCHW, {-1, 3, 4, 4}, {2}, GRAPH_FAILED},
        {"empty_batch", FORMAT_NCHW, {0, 3, 4, 4}, {3}, GRAPH_SUCCESS},
        {"empty_channel", FORMAT_NDHWC, {1, 4, 4, 4, 0}, {0}, GRAPH_SUCCESS},
    };
    const std::vector<std::pair<int64_t, int64_t>> shapeRange;
    for (const auto& testCase : cases) {
        SCOPED_TRACE(testCase.name);
        auto testOp = op::BatchNormGradV3("BatchNormGradV3");
        TENSOR_INPUT_WITH_SHAPE(testOp, dy, testCase.dyShape, DT_FLOAT, testCase.format, shapeRange);
        TENSOR_INPUT_WITH_SHAPE(testOp, weight, testCase.weightShape, DT_FLOAT, FORMAT_ND, shapeRange);

        ASSERT_EQ(InferShapeTest(testOp), testCase.expected);
        if (testCase.expected == GRAPH_SUCCESS) {
            EXPECT_EQ(testOp.GetOutputDesc(0).GetShape().GetDims(), testCase.dyShape);
            EXPECT_EQ(testOp.GetOutputDesc(1).GetShape().GetDims(), testCase.weightShape);
            EXPECT_EQ(testOp.GetOutputDesc(2).GetShape().GetDims(), testCase.weightShape);
        }
    }
}
