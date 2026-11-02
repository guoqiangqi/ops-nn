/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 *
 * @file test_glu_infershape.cpp
 *
 * @brief
 *
 * @version 1.0
 *
 */
#include <gtest/gtest.h>
#include <iostream>
#include <vector>
#include "infershape_test_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_common.h"
#include "../../../op_graph/glu_proto.h"

class GLU : public testing::Test {
protected:
    static void SetUpTestCase() {}

    static void TearDownTestCase() {}
};

TEST_F(GLU, GLU_infershape_diff_test_legal_input)
{
    ge::op::GLU op;
    op.UpdateInputDesc("x", create_desc({4, 4, 4}, ge::DT_FLOAT16));
    op.SetAttr("dim", -1);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto output_y_desc = op.GetOutputDesc(0);
    std::vector<int64_t> expected_output_shape = {4, 4, 2};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(GLU, GLU_infershape_odd_split_dimension_fails)
{
    ge::op::GLU op;
    op.UpdateInputDesc("x", create_desc({4, 5}, ge::DT_FLOAT16));
    op.SetAttr("dim", -1);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_FAILED);
}

TEST_F(GLU, GLU_infershape_dynamic_split_dimension_succeeds)
{
    ge::op::GLU op;
    op.UpdateInputDesc("x", create_desc({4, -1}, ge::DT_FLOAT16));
    op.SetAttr("dim", -1);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
}

TEST_F(GLU, GLU_infershape_unknown_rank_succeeds)
{
    ge::op::GLU op;
    op.UpdateInputDesc("x", create_desc({-2}, ge::DT_FLOAT16));
    op.SetAttr("dim", -1);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
}

TEST_F(GLU, GLU_infershape_negative_axis_lower_bound_succeeds)
{
    ge::op::GLU op;
    op.UpdateInputDesc("x", create_desc({4, 6}, ge::DT_FLOAT16));
    op.SetAttr("dim", -2);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto output_y_desc = op.GetOutputDesc(0);
    std::vector<int64_t> expected_output_shape = {2, 6};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(GLU, GLU_infershape_axis_below_lower_bound_fails)
{
    for (const auto dim : {-3, 2}) {
        ge::op::GLU op;
        op.UpdateInputDesc("x", create_desc({4, 6}, ge::DT_FLOAT16));
        op.SetAttr("dim", dim);
        Runtime2TestParam param{{"dim"}, {}, {}};
        EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_FAILED);
    }
}

TEST_F(GLU, GLU_infershape_zero_split_dimension_succeeds)
{
    ge::op::GLU op;
    op.UpdateInputDesc("x", create_desc({4, 0}, ge::DT_FLOAT16));
    op.SetAttr("dim", -1);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto output_y_desc = op.GetOutputDesc(0);
    std::vector<int64_t> expected_output_shape = {4, 0};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(GLU, GLU_infershape_invalid_negative_dimension_fails)
{
    const auto* op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl("GLU");
    ASSERT_NE(op_impl, nullptr);
    ASSERT_NE(op_impl->infer_shape, nullptr);

    for (const int64_t invalid_dim : {-2, -3}) {
        gert::Shape input_shape = {4, invalid_dim};
        gert::Shape output_shape = {};
        auto holder = gert::InferShapeContextFaker()
                          .SetOpType("GLU")
                          .NodeIoNum(1, 1)
                          .IrInstanceNum({1, 1})
                          .InputShapes({&input_shape})
                          .OutputShapes({&output_shape})
                          .NodeAttrs({{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}})
                          .Build();

        EXPECT_EQ(op_impl->infer_shape(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
    }
}
