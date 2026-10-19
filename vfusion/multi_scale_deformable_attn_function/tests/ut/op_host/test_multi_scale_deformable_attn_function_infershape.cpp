/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file test_multi_scale_deformable_attn_function_infershape.cpp
 * \brief
 */

#include <gtest/gtest.h>
#include <iostream>
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "infershape_test_util.h"
#include "util/math_util.h"
#include "register/op_impl_registry.h"
#include "../../../op_graph/multi_scale_deformable_attn_function_proto.h"

class MultiScaleDeformableAttnFunProto : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MultiScaleDeformableAttnFunProto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MultiScaleDeformableAttnFunProto Test TearDown" << std::endl; }
};

TEST_F(MultiScaleDeformableAttnFunProto, multi_scale_deformable_attn_function_fp32)
{
    ge::op::MultiScaleDeformableAttnFunction op;
    op.UpdateInputDesc("value", create_desc({8, 2, 1, 4}, ge::DT_FLOAT));
    op.UpdateInputDesc("sampling_locations", create_desc({5, 70, 1, 1, 6, 2}, ge::DT_FLOAT));

    std::vector<int64_t> expectedOutShape = {8, 70, 4};
    Runtime2TestParam param{};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    auto outputTensor = op.GetOutputDesc("output");
    EXPECT_EQ(outputTensor.GetShape().GetDims(), expectedOutShape);
}

TEST_F(MultiScaleDeformableAttnFunProto, multi_scale_deformable_attn_function_transposed_layout)
{
    // regular (bs, q, h, l, p, 2) vs transposed (bs, h, l, p, 2, q) are both supported layouts
    ge::op::MultiScaleDeformableAttnFunction op;
    op.UpdateInputDesc("value", create_desc({8, 2, 1, 4}, ge::DT_FLOAT));
    op.UpdateInputDesc("sampling_locations", create_desc({5, 8, 1, 1, 2, 70}, ge::DT_FLOAT));

    std::vector<int64_t> expectedOutShape = {8, 70, 32};
    Runtime2TestParam param{};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    auto outputTensor = op.GetOutputDesc("output");
    EXPECT_EQ(outputTensor.GetShape().GetDims(), expectedOutShape);
}

TEST_F(MultiScaleDeformableAttnFunProto, multi_scale_deformable_attn_function_invalid_rank)
{
    // rank of sampling_locations < 6 must be rejected instead of reading dim5 out of range
    ge::op::MultiScaleDeformableAttnFunction op;
    op.UpdateInputDesc("value", create_desc({8, 2, 1, 4}, ge::DT_FLOAT));
    op.UpdateInputDesc("sampling_locations", create_desc({5, 70, 1, 1, 2}, ge::DT_FLOAT));

    Runtime2TestParam param{};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_FAILED);
}

TEST_F(MultiScaleDeformableAttnFunProto, multi_scale_deformable_attn_function_unknown_rank)
{
    // unknown rank (-2) in sampling_locations -> output is unknown rank
    ge::op::MultiScaleDeformableAttnFunction op;
    op.UpdateInputDesc("value", create_desc({8, 2, 1, 4}, ge::DT_FLOAT));
    op.UpdateInputDesc("sampling_locations", create_desc({-2}, ge::DT_FLOAT));

    Runtime2TestParam param{};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    auto outputTensor = op.GetOutputDesc("output");
    EXPECT_EQ(outputTensor.GetShape().GetDims(), std::vector<int64_t>({-2}));
}

TEST_F(MultiScaleDeformableAttnFunProto, multi_scale_deformable_attn_function_dynamic_layout)
{
    // dim1 unknown (-1): layout undecidable, output propagates (dim0, -1, -1)
    ge::op::MultiScaleDeformableAttnFunction op;
    op.UpdateInputDesc("value", create_desc({8, 2, 1, 4}, ge::DT_FLOAT));
    op.UpdateInputDesc("sampling_locations", create_desc({5, -1, 1, 1, 6, 2}, ge::DT_FLOAT));

    std::vector<int64_t> expectedOutShape = {8, -1, -1};
    Runtime2TestParam param{};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    auto outputTensor = op.GetOutputDesc("output");
    EXPECT_EQ(outputTensor.GetShape().GetDims(), expectedOutShape);
}

TEST_F(MultiScaleDeformableAttnFunProto, multi_scale_deformable_attn_function_dynamic_num_heads)
{
    // regular layout, num_heads (dim2) unknown (-1): y[2] must stay -1,
    // not the bogus product -1 * 4 = -4
    ge::op::MultiScaleDeformableAttnFunction op;
    op.UpdateInputDesc("value", create_desc({8, 2, 1, 4}, ge::DT_FLOAT));
    op.UpdateInputDesc("sampling_locations", create_desc({5, 70, -1, 1, 6, 2}, ge::DT_FLOAT));

    std::vector<int64_t> expectedOutShape = {8, 70, -1};
    Runtime2TestParam param{};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    auto outputTensor = op.GetOutputDesc("output");
    EXPECT_EQ(outputTensor.GetShape().GetDims(), expectedOutShape);
}

TEST_F(MultiScaleDeformableAttnFunProto, multi_scale_deformable_attn_function_dynamic_value_channels)
{
    // value channels (dim3) unknown (-1): y[2] must stay -1,
    // not the bogus product 2 * -1 = -2
    ge::op::MultiScaleDeformableAttnFunction op;
    op.UpdateInputDesc("value", create_desc({8, 2, 1, -1}, ge::DT_FLOAT));
    op.UpdateInputDesc("sampling_locations", create_desc({5, 70, 2, 1, 6, 2}, ge::DT_FLOAT));

    std::vector<int64_t> expectedOutShape = {8, 70, -1};
    Runtime2TestParam param{};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    auto outputTensor = op.GetOutputDesc("output");
    EXPECT_EQ(outputTensor.GetShape().GetDims(), expectedOutShape);
}

TEST_F(MultiScaleDeformableAttnFunProto, multi_scale_deformable_attn_function_dynamic_both_multipliers)
{
    // both multipliers unknown (-1): unknown * unknown must stay -1,
    // not the bogus product (-1) * (-1) = 1
    ge::op::MultiScaleDeformableAttnFunction op;
    op.UpdateInputDesc("value", create_desc({8, 2, 1, -1}, ge::DT_FLOAT));
    op.UpdateInputDesc("sampling_locations", create_desc({5, 70, -1, 1, 6, 2}, ge::DT_FLOAT));

    std::vector<int64_t> expectedOutShape = {8, 70, -1};
    Runtime2TestParam param{};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    auto outputTensor = op.GetOutputDesc("output");
    EXPECT_EQ(outputTensor.GetShape().GetDims(), expectedOutShape);
}

TEST_F(MultiScaleDeformableAttnFunProto, multi_scale_deformable_attn_function_dynamic_value_channels_transposed)
{
    // transposed layout with value channels (dim3) unknown (-1): y[2] must stay -1,
    // not the bogus product 8 * -1 = -8
    ge::op::MultiScaleDeformableAttnFunction op;
    op.UpdateInputDesc("value", create_desc({8, 2, 1, -1}, ge::DT_FLOAT));
    op.UpdateInputDesc("sampling_locations", create_desc({5, 8, 1, 1, 2, 70}, ge::DT_FLOAT));

    std::vector<int64_t> expectedOutShape = {8, 70, -1};
    Runtime2TestParam param{};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    auto outputTensor = op.GetOutputDesc("output");
    EXPECT_EQ(outputTensor.GetShape().GetDims(), expectedOutShape);
}
