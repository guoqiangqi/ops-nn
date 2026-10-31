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
#include "infershape_test_util.h"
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

TEST_F(GLU, GLU_infershape_invalid_negative_split_dimension_fails)
{
    ge::op::GLU op;
    op.UpdateInputDesc("x", create_desc({4, -2}, ge::DT_FLOAT16));
    EXPECT_EQ(op.GetInputDesc("x").GetShape().GetDims(), (std::vector<int64_t>{4, -2}));
    op.SetAttr("dim", -1);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_FAILED);
}
